from ireye4task import test_dataset
import torch
from torchvision.models.video import swin3d_t
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights_path = "../checkpoints/swin_ireye4task.pth"

model = swin3d_t()
model.head = torch.nn.Linear(model.head.in_features, 2)

model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
model.eval()
model.to(device)

all_preds = []
all_targets = []

with torch.no_grad():
    for inputs, targets in test_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())

print("--- Classification Report ---")
print(classification_report(all_targets, all_preds, target_names=['Low Load (0)', 'High Load (1)'], zero_division=0))

print("--- Confusion Matrix ---")
print(confusion_matrix(all_targets, all_preds))