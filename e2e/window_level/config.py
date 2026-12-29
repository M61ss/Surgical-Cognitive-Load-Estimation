import os
import wandb
import logging
import sys
import torch

wandb.login()
wandb_project_name = "SwinTransformer - ETE"

wandb_config = {
    "dataset": "IREye4Task",
    'architecture': 'Swin Transformer',
    'input_channels': 3,    # [Batch_size, Channels, Frames, Height, Width]
    'output_classes': 2,
    'batch_size': 4,
    'learning_rate': 1e-3,
    'dropout': 0.5,
    "epoches": 20,
    'weight_decay': 0.00
}

run = wandb.init(project=wandb_project_name, config=wandb_config)
logging.basicConfig(stream=sys.stdout, level=logging.INFO)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

checkpoint_dir = os.path.join(os.path.dirname(__file__), 'checkpoints')
os.makedirs(checkpoint_dir, exist_ok=True)