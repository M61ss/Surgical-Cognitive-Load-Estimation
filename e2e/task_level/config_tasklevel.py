import os
import wandb
import logging
import sys
import torch

wandb.login()
wandb_project_name = "MIL - Task Level Classification"

wandb_config = {
    "dataset": "IREye4Task",
    'architecture': 'R3D CNN + Attention',
    'input_channels': 3,    
    'output_classes': 2,
    'batch_size': 1,
    'learning_rate': 1e-4,
    'dropout': 0.3,
    "epoches": 15,
    'weight_decay': 1e-4,
    'encoder': "cnn",
    'test': True,
    'freeze_encoder_stages': 2
}

run = wandb.init(project=wandb_project_name, config=wandb_config)
logging.basicConfig(stream=sys.stdout, level=logging.INFO)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

checkpoint_dir = os.path.join(os.path.dirname(__file__), 'checkpoints')
os.makedirs(checkpoint_dir, exist_ok=True)