from datasets.ireye4task import DATASET_DIR, VIDEO_SUBJECTS, loso
from e2e.task_level.config_tasklevel import checkpoint_dir, run, device
from models.attentionmil import AttentionMIL
import torch
import torch.nn as nn
import torch.optim as optim
import os
import numpy as np
from torch.utils.data import DataLoader
from torchvision.models.video import swin3d_t, Swin3D_T_Weights
from torchvision.models.video import r3d_18, R3D_18_Weights
from torchvision.transforms import v2
from sklearn.metrics import classification_report, confusion_matrix
from utilities.earlystopper import EarlyStopping

# 1. Configurazione del dispositivo
print(f"Device: {device}")

# 2. Select the pretrained encoder and its normalization statistics
encoder_name = run.config["encoder"]
if encoder_name == "swin":
    weights = Swin3D_T_Weights.DEFAULT
    checkpoint_name = "swin_ireye4task_tasklevel.pth"
elif encoder_name in {"cnn", "r3d_18"}:
    weights = R3D_18_Weights.DEFAULT
    checkpoint_name = 'r3d_tasklevel.pth'
else:
    raise ValueError(f"Unsupported encoder configured: {encoder_name}")

weight_transforms = weights.transforms()
train_transform = v2.Compose([
    v2.Grayscale(num_output_channels=3),
    v2.RandomResizedCrop(
        size=(224, 224),
        scale=(0.85, 1.0),
        ratio=(1.0, 1.0),
        antialias=True,
    ),
    v2.RandomHorizontalFlip(p=0.5),
    v2.ColorJitter(brightness=0.2, contrast=0.2),
    v2.Normalize(mean=weight_transforms.mean, std=weight_transforms.std),
])
eval_transform = v2.Compose([
    v2.Grayscale(num_output_channels=3),
    v2.Normalize(mean=weight_transforms.mean, std=weight_transforms.std),
])

# 3. Prepare the leave-one-subject-out folds
subject_ids = VIDEO_SUBJECTS
if len(subject_ids) < 3:
    raise RuntimeError("LOSO training requires at least three subjects")

batch_size = run.config['batch_size']


def collate_task_bags(batch):
    bags, labels = zip(*batch)
    return list(bags), torch.tensor(labels, dtype=torch.long)


loader_args = {
    "batch_size": batch_size,
    "num_workers": 4,
    "pin_memory": False,
    "collate_fn": collate_task_bags,
}
criterion = nn.CrossEntropyLoss()

use_amp = device.type == "cuda"

# 4. Leave-one-subject-out training
num_epochs = run.config['epoches']
checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)
os.makedirs(checkpoint_dir, exist_ok=True)
test_enabled = run.config['test']
best_checkpoint_state = None
best_checkpoint_val_loss = float("inf")
best_checkpoint_fold = None
fold_test_losses = []
fold_calibrated_test_losses = []
fold_test_accuracies = []
all_test_targets = []
all_test_preds = []
best_checkpoint_temperature = None


def fit_temperature(logits, targets):
    log_temperature = torch.zeros(
        (), dtype=logits.dtype, device=logits.device, requires_grad=True
    )
    temperature_optimizer = optim.LBFGS(
        [log_temperature], lr=0.1, max_iter=50, line_search_fn="strong_wolfe"
    )

    def closure():
        temperature_optimizer.zero_grad()
        loss = criterion(logits / log_temperature.exp(), targets)
        loss.backward()
        return loss

    temperature_optimizer.step(closure)
    return log_temperature.detach().exp()


def create_model():
    if encoder_name == "swin":
        encoder = swin3d_t(weights=weights)
        embedding_dim = encoder.head.in_features
        encoder.head = nn.Identity()
    else:
        encoder = r3d_18(weights=weights)
        embedding_dim = encoder.fc.in_features
        encoder.fc = nn.Identity()

    return AttentionMIL(
        encoder,
        embedding_dim,
        dropout=run.config["dropout"],
        num_classes=run.config["output_classes"],
        window_batch_size=run.config["batch_size"],
        freeze_encoder_stages=run.config["freeze_encoder_stages"],
    ).to(device)

for fold_index, (test_subject, train_dataset, val_dataset, test_dataset) in enumerate(
    loso(
        subjects=subject_ids,
        train_transform=train_transform,
        eval_transform=eval_transform,
        dataset_dir=DATASET_DIR,
        modality="video",
        mil=True,
        num_frames=32,
        frame_stride=4,
        clip_stride=64,
        min_frames=32
    )
):
    val_subject = subject_ids[(fold_index + 1) % len(subject_ids)]
    print(
        f"\nLOSO fold {fold_index + 1}/{len(subject_ids)}: "
        f"train={len(subject_ids) - 2} subjects, "
        f"validation={val_subject}, test={test_subject}"
    )
    fold_subject_splits = (
        [subject for subject in subject_ids if subject not in {test_subject, val_subject}],
        [val_subject],
        [test_subject],
    )
    for split_name, dataset in (
        ("training", train_dataset),
        ("validation", val_dataset),
        ("test", test_dataset),
    ):
        if len(dataset) == 0:
            raise RuntimeError(
                f"The {split_name} set is empty in LOSO fold "
                f"{fold_index + 1} (subjects: {fold_subject_splits})"
            )

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_args)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_args)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_args)

    model = create_model()
    base_lr = run.config['learning_rate']
    encoder_lr = base_lr * 0.1
    mil_head_lr = base_lr
    mil_head_parameters = (
        list(model.attention_v.parameters())
        + list(model.attention_u.parameters())
        + list(model.attention_w.parameters())
        + list(model.classifier.parameters())
    )
    optimizer = optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': encoder_lr},
        {'params': mil_head_parameters, 'lr': mil_head_lr},
    ], weight_decay=run.config['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=2, factor=0.5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    early_stop = EarlyStopping(delta=0.001, patience=5, verbose=True)
    fold_best_loss = float("inf")
    fold_best_epoch = 0
    fold_best_state = None

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for batch_idx, batch in enumerate(train_loader):
            bags, targets = batch
            targets = targets.to(device, non_blocking=True)

            if batch_idx == 0 and epoch == 0:
                print("Task bag window dimensions: ", [bag.shape for bag in bags])
                print("Targets: ", targets)

            optimizer.zero_grad()

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(bags)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * targets.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += targets.size(0)
            correct_train += (predicted == targets).sum().item()

        if total_train == 0:
            raise RuntimeError(f"The training set is empty in LOSO fold {fold_index + 1}")
        train_acc = correct_train / total_train
        train_loss = running_loss / total_train

        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        val_preds_list = []

        with torch.no_grad():
            for batch in val_loader:
                bags, targets = batch
                targets = targets.to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    outputs = model(bags)
                    loss = criterion(outputs, targets)

                val_loss += loss.item() * targets.size(0)
                _, predicted = torch.max(outputs, 1)
                total_val += targets.size(0)
                correct_val += (predicted == targets).sum().item()
                val_preds_list.extend(predicted.cpu().numpy())

        if total_val == 0:
            raise RuntimeError(
                f"The validation set is empty in LOSO fold {fold_index + 1}"
            )
        val_acc = correct_val / total_val
        val_loss /= total_val

        run.log({
            'fold': fold_index + 1,
            'test_subject': int(test_subject),
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'encoder_lr': optimizer.param_groups[0]['lr'],
            'mil_head_lr': optimizer.param_groups[1]['lr'],
        })
        scheduler.step(val_loss)

        is_best = (
            early_stop.best_loss is None
            or val_loss < early_stop.best_loss - early_stop.delta
        )
        early_stop.check_early_stop(val_loss)
        if is_best:
            fold_best_loss = val_loss
            fold_best_epoch = epoch + 1
            fold_best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

        unique_preds, counts = np.unique(val_preds_list, return_counts=True)
        pred_distribution = dict(zip(unique_preds, counts))
        print(
            f"Fold [{fold_index + 1:02d}/{len(subject_ids)}] "
            f"Epoch [{epoch + 1:02d}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f}"
        )
        print(f"-> Validation predictions: {pred_distribution}")

        if early_stop.stop_training:
            print(f"Early stopping fold {fold_index + 1} at epoch {epoch + 1}")
            break

    if fold_best_state is None:
        raise RuntimeError(f"No best model was saved for LOSO fold {fold_index + 1}")
    model.load_state_dict(fold_best_state)
    print(
        f"Fold {fold_index + 1} best validation loss: "
        f"{fold_best_loss:.4f} at epoch {fold_best_epoch}"
    )

    model.eval()
    validation_logits = []
    validation_targets = []
    with torch.no_grad():
        for batch in val_loader:
            bags, targets = batch
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(bags)

            validation_logits.append(outputs.float())
            validation_targets.append(targets)

    validation_logits = torch.cat(validation_logits)
    validation_targets = torch.cat(validation_targets)
    temperature = fit_temperature(validation_logits, validation_targets)
    calibrated_val_loss = criterion(
        validation_logits / temperature, validation_targets
    ).item()
    print(
        f"Fold {fold_index + 1} validation temperature: {temperature.item():.4f} "
        f"(loss {fold_best_loss:.4f} -> {calibrated_val_loss:.4f})"
    )
    run.log({
        "fold_temperature": temperature.item(),
        "fold_calibrated_val_loss": calibrated_val_loss,
    })

    if fold_best_loss < best_checkpoint_val_loss:
        best_checkpoint_val_loss = fold_best_loss
        best_checkpoint_state = fold_best_state
        best_checkpoint_fold = fold_index + 1
        best_checkpoint_temperature = temperature.item()

    if test_enabled:
        model.eval()
        test_loss = 0.0
        calibrated_test_loss = 0.0
        correct_test = 0
        total_test = 0

        with torch.no_grad():
            for batch in test_loader:
                bags, targets = batch
                targets = targets.to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    outputs = model(bags)
                    loss = criterion(outputs, targets)
                    calibrated_loss = criterion(outputs / temperature, targets)

                _, predicted = torch.max(outputs, 1)
                test_loss += loss.item() * targets.size(0)
                calibrated_test_loss += calibrated_loss.item() * targets.size(0)
                total_test += targets.size(0)
                correct_test += (predicted == targets).sum().item()
                all_test_targets.extend(targets.cpu().numpy())
                all_test_preds.extend(predicted.cpu().numpy())

        if total_test == 0:
            raise RuntimeError(
                f"The test set is empty in LOSO fold {fold_index + 1}"
            )

        fold_test_loss = test_loss / total_test
        fold_calibrated_test_loss = calibrated_test_loss / total_test
        fold_test_acc = correct_test / total_test
        fold_test_losses.append(fold_test_loss)
        fold_calibrated_test_losses.append(fold_calibrated_test_loss)
        fold_test_accuracies.append(fold_test_acc)
        run.log({
            'fold_test_loss': fold_test_loss,
            'fold_calibrated_test_loss': fold_calibrated_test_loss,
            'fold_test_acc': fold_test_acc,
        })
        print(
            f"Held-out subject {test_subject}: "
            f"Test Loss: {fold_test_loss:.4f} -> "
            f"Calibrated: {fold_calibrated_test_loss:.4f} - "
            f"Test Acc: {fold_test_acc:.4f}"
        )

    del model, optimizer, scheduler, scaler

if best_checkpoint_state is None:
    raise RuntimeError("LOSO training completed without a best checkpoint")
if best_checkpoint_temperature is None:
    raise RuntimeError("LOSO training completed without a calibrated temperature")
torch.save(best_checkpoint_state, checkpoint_path)
temperature_path = checkpoint_path.removesuffix(".pth") + "_temperature.pt"
torch.save(best_checkpoint_temperature, temperature_path)
print(
    f"Saved best LOSO checkpoint from fold {best_checkpoint_fold} "
    f"(validation loss {best_checkpoint_val_loss:.4f}) to {checkpoint_path}"
)
print(f"Saved its temperature ({best_checkpoint_temperature:.4f}) to {temperature_path}")

if test_enabled:
    mean_test_loss = float(np.mean(fold_test_losses))
    mean_calibrated_test_loss = float(np.mean(fold_calibrated_test_losses))
    mean_test_acc = float(np.mean(fold_test_accuracies))
    run.log({
        "loso_test_loss_mean": mean_test_loss,
        "loso_calibrated_test_loss_mean": mean_calibrated_test_loss,
        "loso_test_acc_mean": mean_test_acc,
    })
    print(
        f"LOSO mean per-subject Test Loss: {mean_test_loss:.4f} -> "
        f"Calibrated: {mean_calibrated_test_loss:.4f} - "
        f"Test Acc: {mean_test_acc:.4f}"
    )
    print("--- Pooled Classification Report ---")
    print(classification_report(
        all_test_targets,
        all_test_preds,
        target_names=["Low Load (0)", "High Load (1)"],
        zero_division=0,
    ))
    print("--- Pooled Confusion Matrix ---")
    print(confusion_matrix(all_test_targets, all_test_preds))

