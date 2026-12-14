import copy
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

import numpy as np

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
import tyro
import wandb

from datasets.ireye4task import ALL_SUBJECTS, VIDEO_SUBJECTS, IREye4Task, loso
from models.transformer import TransformerClassifier
from utilities.earlystopper import EarlyStopping


@dataclass(frozen=True)
class Config:
    """Hyperparameters of the run, logged to wandb. Change the defaults here, or a value from the command line."""
    dataset: str = 'IREye4Task - LOSO'
    architecture: str = 'Vanilla TC CLS + Pos'

    # ---- Dataset: one clip of num_frames frames every clip_stride frames, one every frame_stride, inside each action

    modality: str = 'pupil'
    pupil_features: tuple[str, ...] = ('diameter',)  # any of x, y, diameter: projected to d_model
    group_by: str = 'action'                    # action, trial or block
    num_frames: int = 32                        # frames per clip
    frame_stride: int = 5                       # one frame every frame_stride
    clip_stride: int = 160                      # frames between the starts of two clips
    batch_size: int = 1                         # clips per batch
    num_workers: int = 0                        # the features are in memory: workers only add their start-up time
    subjects: tuple[int, ...] = tuple(VIDEO_SUBJECTS)  # subjects with video; ALL_SUBJECTS adds 15 and 20

    # ---- Model

    num_classes: int = 1
    d_model: int = 16                           # size of the tokens: the pupil features are projected to it
    n_head: int = 2                             # must divide d_model
    num_layers: int = 4                         # the old config said 1, but the model always used 4
    max_len: int = 64                           # longest sequence of the positional embedding, at least num_frames

    # ---- Training

    learning_rate: float = 1e-4
    num_epochs: int = 50
    early_stop_patience: int = 10
    early_stop_delta: float = 0.001


def test(model, test_dl, loss_fn, device):
    """Print the scores of the model on test_dl and return (accuracy, F1)."""
    model.eval()

    y_pred = torch.empty(0)
    y_true = torch.empty(0)
    test_loss = 0
    with torch.no_grad():
        for x, y in test_dl:
            x = x.to(device)
            y = y.float().unsqueeze(-1).to(device)

            pred = model(x)
            loss = loss_fn(pred, y)
            test_loss += loss.item()
            y_pred = torch.concat([y_pred, torch.round(torch.sigmoid(pred.cpu()))])
            y_true = torch.concat([y_true, y.cpu()])

    # zero_division=0: precision, recall and F1 are 0 instead of 0/0 when the model predicts
    # no positive (or the subject has none). labels=[0, 1]: always a 2x2 confusion matrix.
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    print(f'Average test loss:  {test_loss / len(test_dl)}')
    print(f'Accuracy:           {accuracy}')
    print(f'Precision:          {precision_score(y_true, y_pred, zero_division=0)}')
    print(f'Recall:             {recall_score(y_true, y_pred, zero_division=0)}')
    print(f'F1:                 {f1}')
    print('Confusion matrix:')
    print(f'{confusion_matrix(y_true, y_pred, labels=[0, 1])}')
    return accuracy, f1


if __name__ == "__main__":

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Defaults from Config, overridden from the command line, e.g. --learning-rate 3e-4 (see --help)
    config = tyro.cli(Config)

    wandb.login()
    wandb_project_name = "Transformer Classification Head"
    run = wandb.init(project=wandb_project_name, config=asdict(config))

    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    print('Device:', device)

    print('Config:')
    for key, value in asdict(config).items():
        print(f' - {key} : {value}')

    num_epochs = config.num_epochs

    test_accuracies = []
    test_f1s = []

    # Only the best weights of the whole LOSO are saved, in classification/transformer/checkpoints
    WEIGHTS_PATH = Path(__file__).parent / 'checkpoints' / f'{run.name}.pth'
    WEIGHTS_PATH.parent.mkdir(exist_ok=True)

    best_val_loss = float('inf')
    best_val_loss_coords = (-1, -1)     # (fold, epoch)

    # Leave-one-subject-out: test on one subject, validate on the next one, train on the others.
    # The annotations are read once and cached: only the first fold takes a few seconds to load.
    folds = loso(
        list(config.subjects),
        modality=config.modality,
        pupil_features=config.pupil_features,
        group_by=config.group_by,
        num_frames=config.num_frames,
        frame_stride=config.frame_stride,
        clip_stride=config.clip_stride,
    )
    for fold_number, (test_subject, train_fold, val_fold, test_fold) in enumerate(folds):
        print('#' * 20)
        print(f'FOLD {fold_number}: test subject {test_subject}')
        print(f'{len(train_fold)} train, {len(val_fold)} validation, {len(test_fold)} test clips')
        print('#' * 20)

        # TransformerClassifier returns the CLS embedding (d_model): the last linear layer is the classification head.
        # The projection is needed because LayerNorm cancels the input when d_model is 1 (a single pupil feature).
        model = nn.Sequential(
            nn.Linear(len(config.pupil_features), config.d_model),
            TransformerClassifier(
                d_model=config.d_model,
                nhead=config.n_head,
                num_classes=config.num_classes,
                num_layers=config.num_layers,
                max_len=config.max_len,
            ),
            nn.Linear(config.d_model, config.num_classes),
        ).to(device)

        loss_fn = nn.BCEWithLogitsLoss().to(device)
        opt = Adam(model.parameters(), lr=config.learning_rate)
        early_stop = EarlyStopping(delta=config.early_stop_delta, patience=config.early_stop_patience, verbose=True)

        # Best weights of this fold, kept in memory only for its test: the global best ones may come
        # from another fold, which was trained on the test subject of this one
        fold_best_val_loss = float('inf')
        fold_best_weights = None

        train_dl = DataLoader(train_fold, batch_size=config.batch_size, num_workers=config.num_workers, shuffle=True)
        val_dl = DataLoader(val_fold, batch_size=config.batch_size, num_workers=config.num_workers)
        test_dl = DataLoader(test_fold, batch_size=config.batch_size, num_workers=config.num_workers)

        for epoch in range(num_epochs):
            print("=" * 20)
            print(f"EPOCH {epoch + 1}/{num_epochs}")

            model.train()

            train_loss = 0
            for i, (x, y) in enumerate(train_dl):
                x = x.to(device)                            # (batch_size, num_frames, len(pupil_features))
                y = y.float().unsqueeze(-1).to(device)      # (batch_size, 1)

                opt.zero_grad()
                y_pred = model(x)
                loss = loss_fn(y_pred, y)
                loss.backward()

                opt.step()

                train_loss += loss.item()
                print(f"\t{i}/{len(train_dl)} train_loss: {loss.item():.4f}")

            train_loss /= len(train_dl)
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

                val_loss /= len(val_dl)
                print(f"\tAverage validation loss: {val_loss:.4f}")
                run.log({
                    'validation_loss': val_loss,
                    'validation_accuracy': accuracy_score(val_true, val_pred),
                    'validation_precision': precision_score(val_true, val_pred, zero_division=0),
                    'validation_recall': recall_score(val_true, val_pred, zero_division=0),
                })

                if val_loss < fold_best_val_loss:
                    fold_best_val_loss = val_loss
                    fold_best_weights = copy.deepcopy(model.state_dict())

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_loss_coords = (fold_number, epoch)
                    torch.save(model.state_dict(), WEIGHTS_PATH)

                early_stop.check_early_stop(val_loss)

            if early_stop.stop_training:
                print('#' * 20)
                print(f"EARLY STOPPING REACHED at epoch {epoch}")
                print('#' * 20)
                break

        print(f"TRAINING COMPLETED!")

        print('-' * 20)
        print('TEST (with fold\'s best weights)')
        model.load_state_dict(fold_best_weights)
        accuracy, f1 = test(model, test_dl, loss_fn, device)
        test_accuracies.append(accuracy)
        test_f1s.append(f1)

    print('LOSO COMPLETED!')
    print(f'Average accuracy:\t{np.mean(np.array(test_accuracies))} +- {np.std(np.array(test_accuracies))}')
    print(f'Average F1-score:\t{np.mean(np.array(test_f1s))} +- {np.std(np.array(test_f1s))}')

    # The global best model has seen every subject of the LOSO but the test one of its fold:
    # test it on the subjects left out of the LOSO (by default 15 and 20, without video)
    unseen_subjects = [s for s in ALL_SUBJECTS if s not in config.subjects]
    best_fold, best_epoch = best_val_loss_coords
    print('-' * 20)
    print(f'FINAL TEST (with global best weights: fold {best_fold}, epoch {best_epoch + 1}, '
          f'validation loss {best_val_loss:.4f})')
    if unseen_subjects:
        print(f'Subjects never used in the LOSO: {unseen_subjects}')
        final_test_dataset = IREye4Task(
            unseen_subjects,
            modality=config.modality,
            pupil_features=config.pupil_features,
            group_by=config.group_by,
            num_frames=config.num_frames,
            frame_stride=config.frame_stride,
            clip_stride=config.clip_stride,
        )
        final_test_dl = DataLoader(final_test_dataset, batch_size=config.batch_size, num_workers=config.num_workers)
        model.load_state_dict(torch.load(WEIGHTS_PATH, weights_only=True))
        test(model, final_test_dl, loss_fn, device)
    else:
        print('Skipped: the LOSO used all the subjects, none is left to test on')
