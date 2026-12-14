import logging
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

import numpy as np

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
import tyro
import wandb

from datasets.ireye4task import IREye4Task, TRAIN_SUBJECTS, VAL_SUBJECTS, TEST_SUBJECTS
from models.lstm import LightLSTM
from models.mil import MIL
from models.transformer import TransformerClassifier
from utilities.earlystopper import EarlyStopping


@dataclass(frozen=True)
class Config:
    """Hyperparameters of the run, logged to wandb. Change the defaults here, or a value from the command line."""
    dataset: str = 'IREye4Task - Hold-out'
    architecture: str = 'MIL'

    # ---- Dataset: one bag per trial, windows of num_frames frames taken every frame_stride frames

    modality: str = 'pupil'
    pupil_features: tuple[str, ...] = ('x', 'y', 'diameter')  # any of x, y, diameter: one encoder input each
    group_by: str = 'trial'                     # action, trial or block
    num_frames: int = 32                        # frames per window
    frame_stride: int = 4                       # one frame every frame_stride
    min_frames: int = 16                        # keep the last, incomplete window if it has at least these frames
    batch_size: int = 1                         # bags have a different number of windows: 1 keeps the default collate
    num_workers: int = 0                        # the features are in memory: workers only add their start-up time

    # ---- Model

    encoder: Literal['lstm', 'transformer'] = 'lstm'            # turns each window into an embedding
    mil_mode: Literal['attentive', 'average'] = 'attentive'     # how the windows of a bag are combined
    output_dim: int = 1
    hidden_dim: int = 16                        # size of the window embedding: even, and a multiple of n_head
    num_layers: int = 4
    n_head: int = 2                             # only for the transformer

    # ---- Training

    learning_rate: float = 1e-4
    num_epochs: int = 50
    early_stop_patience: int = 7
    early_stop_delta: float = 0.001


def build_model(config):
    """MIL model with the encoder and the mode chosen in config (also used by loso_train)."""
    num_features = len(config.pupil_features)
    if config.encoder == 'lstm':
        encoder = LightLSTM(
            input_size=num_features,
            out_size=config.output_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
        )
    elif config.encoder == 'transformer':
        # The transformer keeps the size of its input: project the pupil features to hidden_dim first
        encoder = nn.Sequential(
            nn.Linear(num_features, config.hidden_dim),
            TransformerClassifier(
                num_classes=config.output_dim,
                d_model=config.hidden_dim,
                nhead=config.n_head,
                num_layers=config.num_layers,
                max_len=config.num_frames,
            ),
        )
    else:
        raise ValueError("encoder must be 'lstm' or 'transformer'")

    return MIL(
        encoder=encoder,
        embed_dim=config.hidden_dim,
        out_dim=config.output_dim,
        mode=config.mil_mode,
    )


if __name__ == "__main__":

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Defaults from Config, overridden from the command line, e.g. --learning-rate 3e-4 (see --help)
    config = tyro.cli(Config)

    wandb.login()
    wandb_project_name = "MIL Classification Head"
    run = wandb.init(project=wandb_project_name, config=asdict(config))

    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    print('Device:', device)

    start_time = time.perf_counter()
    train_dataset = IREye4Task(
        TRAIN_SUBJECTS,
        modality=config.modality,
        pupil_features=config.pupil_features,
        mil=True,
        group_by=config.group_by,
        num_frames=config.num_frames,
        frame_stride=config.frame_stride,
        min_frames=config.min_frames,
    )
    val_dataset = IREye4Task(
        VAL_SUBJECTS,
        modality=config.modality,
        pupil_features=config.pupil_features,
        mil=True,
        group_by=config.group_by,
        num_frames=config.num_frames,
        frame_stride=config.frame_stride,
        min_frames=config.min_frames,
    )
    test_dataset = IREye4Task(
        TEST_SUBJECTS,
        modality=config.modality,
        pupil_features=config.pupil_features,
        mil=True,
        group_by=config.group_by,
        num_frames=config.num_frames,
        frame_stride=config.frame_stride,
        min_frames=config.min_frames,
    )

    print(f"Dataset loaded in {time.perf_counter() - start_time:.3f} s")
    for name, ds in (("Train", train_dataset), ("Validation", val_dataset), ("Test", test_dataset)):
        windows = [len(sample.rows) for sample in ds.samples]
        print(f"{name}: {len(ds)} bags, windows per bag min/median/max = "
              f"{min(windows)}/{int(np.median(windows))}/{max(windows)}")

    model = build_model(config).to(device)

    num_epochs = config.num_epochs

    loss_fn = nn.BCEWithLogitsLoss().to(device)
    opt = Adam(model.parameters(), lr=config.learning_rate)
    early_stop = EarlyStopping(delta=config.early_stop_delta, patience=config.early_stop_patience, verbose=True)

    # Weights are saved in classification/mil/checkpoints, wherever the script is launched from
    WEIGHTS_PATH = Path(__file__).parent / 'checkpoints' / f'{run.name}.pth'
    WEIGHTS_PATH.parent.mkdir(exist_ok=True)

    best_val_loss = float('inf')
    best_val_loss_epoch = -1

    for epoch in range(num_epochs):
        print("=" * 20)
        print(f"EPOCH {epoch + 1}/{num_epochs}")

        train_dl = DataLoader(train_dataset, batch_size=config.batch_size, num_workers=config.num_workers, shuffle=True)
        val_dl = DataLoader(val_dataset, batch_size=config.batch_size, num_workers=config.num_workers)

        model.train()

        train_loss = 0
        for i, (x, y) in enumerate(train_dl):
            x = x.to(device)                            # (1, K, num_frames, len(pupil_features))
            y = y.float().unsqueeze(-1).to(device)      # (1, 1)

            opt.zero_grad()
            y_pred = model(x)
            loss = loss_fn(y_pred, y)
            loss.backward()

            opt.step()

            train_loss += loss.item()
            print(f"\t{i}/{len(train_dl.dataset)} train_loss: {loss.item():.4f}")

        train_loss /= len(train_dl.dataset)
        print(f"\tAverage train loss: {train_loss:.4f}")
        run.log({'train_loss': train_loss})

        with torch.no_grad():
            model.eval()

            val_loss = 0
            val_pred = torch.empty(0)
            val_true = torch.empty(0)
            for x, y in val_dl:
                x = x.to(device)
                y = y.float().unsqueeze(-1).to(device)

                y_pred = model(x)
                loss = loss_fn(y_pred, y)
                val_loss += loss.item()
                val_pred = torch.concat([val_pred, torch.round(torch.sigmoid(y_pred.cpu()))])
                val_true = torch.concat([val_true, y.cpu()])

            val_loss /= len(val_dl.dataset)
            print(f"\tAverage validation loss: {val_loss:.4f}")
            run.log({
                'validation_loss': val_loss,
                'validation_accuracy': accuracy_score(val_true, val_pred),
                'validation_precision': precision_score(val_true, val_pred, zero_division=0),
                'validation_recall': recall_score(val_true, val_pred, zero_division=0),
            })

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_loss_epoch = epoch + 1
                torch.save(model.state_dict(), WEIGHTS_PATH)

            early_stop.check_early_stop(val_loss)

            if early_stop.stop_training:
                print('#' * 20)
                print(f"EARLY STOPPING REACHED at epoch {epoch}")
                print('#' * 20)
                break

    print(f"TRAINING COMPLETED!")
    print(f"best_metric: {best_val_loss:.4f} at epoch: {best_val_loss_epoch}")

    print('-' * 20)
    print('TEST (with best weights)')
    with torch.no_grad():
        test_dl = DataLoader(test_dataset, batch_size=config.batch_size, num_workers=config.num_workers)

        model.load_state_dict(torch.load(WEIGHTS_PATH, weights_only=True))
        model.eval()

        y_pred = torch.empty(0)
        y_true = torch.empty(0)
        test_loss = 0
        for x, y in test_dl:
            x = x.to(device)
            y = y.float().unsqueeze(-1).to(device)

            pred = model(x)
            loss = loss_fn(pred, y)
            test_loss += loss.item()
            y_pred = torch.concat(
                [y_pred, torch.round(torch.sigmoid(pred.cpu()))])
            y_true = torch.concat([y_true, y.cpu()])

        # zero_division=0: precision, recall and F1 are 0 instead of 0/0 when the model predicts
        # no positive (or the subject has none). labels=[0, 1]: always a 2x2 confusion matrix.
        print(f'Average test loss:  {test_loss / len(test_dl.dataset)}')
        print(f'Accuracy:           {accuracy_score(y_true, y_pred)}')
        print(f'Precision:          {precision_score(y_true, y_pred, zero_division=0)}')
        print(f'Recall:             {recall_score(y_true, y_pred, zero_division=0)}')
        print(f'F1:                 {f1_score(y_true, y_pred, zero_division=0)}')
        print('Confusion matrix:')
        print(f'{confusion_matrix(y_true, y_pred, labels=[0, 1])}')
