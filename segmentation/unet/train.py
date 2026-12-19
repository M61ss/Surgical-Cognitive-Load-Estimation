from math import ceil
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.optim import Adam
import monai
from monai.networks.nets import UNet
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
import tyro
import wandb

from datasets.openeds import train_dl, val_dl, test_dl
from utilities.earlystopper import EarlyStopping


@dataclass(frozen=True)
class Config:
    """Hyperparameters of the run, logged to wandb. Change the defaults here, or a value from the command line."""
    dataset: str = 'OpenEDS-blur-augmented'
    architecture: str = 'UNet'

    # ---- Model

    input_channels: int = 1
    output_channels: int = 4
    channels: tuple[int, ...] = (8, 16, 32, 64, 128)
    strides: tuple[int, ...] = (2, 2, 2, 2)
    num_res_units: int = 3
    dropout: float = 0.4

    # ---- Training

    learning_rate: float = 1e-4
    num_epochs: int = 100
    early_stop_patience: int = 10
    early_stop_delta: float = 0.001


if __name__ == "__main__":
    # Defaults from Config, overridden from the command line, e.g. --learning-rate 3e-4 (see --help)
    config = tyro.cli(Config)

    wandb.login()
    wandb_project_name = "UNet"
    run = wandb.init(project=wandb_project_name, config=asdict(config))

    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    monai.config.print_config()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = UNet(
        spatial_dims=2,
        in_channels=config.input_channels,
        out_channels=config.output_channels,
        channels=config.channels,
        strides=config.strides,
        num_res_units=config.num_res_units,
        dropout=config.dropout
    ).to(device)

    loss_fun = DiceLoss(
        softmax=True
    )

    optimizer = Adam(model.parameters(), lr=config.learning_rate)

    # Weights are saved in segmentation/unet/checkpoints, wherever the script is launched from
    WEIGHTS_PATH = Path(__file__).parent / 'checkpoints' / f'{run.name}.pth'
    WEIGHTS_PATH.parent.mkdir(exist_ok=True)

    best_val_loss = float('inf')
    best_val_loss_epoch = -1

    early_stop = EarlyStopping(delta=config.early_stop_delta, patience=config.early_stop_patience, verbose=True)

    for epoch in range(config.num_epochs):
        print("=" * 20)
        print(f"EPOCH {epoch + 1}/{config.num_epochs}")
                
        train_num_batches = ceil(len(train_dl.dataset) / float(train_dl.batch_size))
        val_num_batches = ceil(len(val_dl.dataset) / float(val_dl.batch_size))

        train_loss = 0
        val_loss = 0

        model.train()
        for i, train_batch in enumerate(train_dl):
            train_imgs = train_batch['img'].to(device)
            train_masks = train_batch['mask'].to(device)
            train_labels = train_batch['label'].permute(0, 1, 3, 2).to(device)

            optimizer.zero_grad()
            pred = model(train_imgs)
            loss = loss_fun(pred, train_labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            print(f"\t{i}/{train_num_batches} train_loss: {loss.item():.4f}")

        train_loss /= train_num_batches
        print(f"\tAverage train loss: {train_loss:.4f}")
        run.log({'train_loss': train_loss})

        with torch.no_grad():
            model.eval()
            for val_batch in val_dl:
                val_imgs = val_batch['img'].to(device)
                val_masks = val_batch['mask'].to(device)
                val_labels = val_batch['label'].permute(0, 1, 3, 2).to(device)

                pred = model(val_imgs)
                loss = loss_fun(pred, val_labels)
                val_loss += loss.item()

            val_loss /= val_num_batches
            print(f"\tAverage validation loss: {val_loss:.4f}")
            run.log({'validation_loss': val_loss})

            early_stop.check_early_stop(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_loss_epoch = epoch + 1
                torch.save(model.state_dict(), WEIGHTS_PATH)

            if early_stop.stop_training:
                print('#' * 20)
                print(f"EARLY STOPPING REACHED at epoch {epoch}")
                print('#' * 20)
                break

    print(f"TRAIN COMPLETED!")
    print(f"best_metric: {best_val_loss:.4f} at epoch: {best_val_loss_epoch}")

    dice_metric = DiceMetric(
        num_classes=model.out_channels
    )

    print('-' * 20)
    print('TEST (with best weights)')
    with torch.no_grad():
        model.load_state_dict(torch.load(WEIGHTS_PATH, weights_only=True))
        model.eval()

        test_num_batches = ceil(len(test_dl.dataset) / float(test_dl.batch_size))
        test_loss = 0

        for test_batch in test_dl:
            test_imgs = test_batch['img'].to(device)
            test_masks = test_batch['mask'].to(device)
            test_labels = test_batch['label'].permute(0, 1, 3, 2).to(device)
            pred_labels = model(test_imgs)
            loss = loss_fun(pred_labels, test_labels)
            dice_metric(pred_labels, test_labels)
            test_loss += loss.item()

        test_loss /= test_num_batches
        print('-' * 20)
        print(f"Average test loss: {test_loss:.4f}")
        print('-' * 20)
        print(f'Dice metric: {dice_metric.aggregate(reduction="mean").item():.4f}')
        print('-' * 20)

    wandb.finish()