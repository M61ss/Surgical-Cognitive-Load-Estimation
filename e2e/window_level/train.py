from datasets.ireye4task import train_dataset, val_dataset
from e2e.window_level.config import checkpoint_dir, run, device
import torch
import torch.nn as nn
import torch.optim as optim
import os
import numpy as np
from torch.utils.data import DataLoader
from torchvision.models.video import swin3d_t, Swin3D_T_Weights

# 1. Configurazione del dispositivo
print(f"Device: {device}")

# 2. Setup DataLoaders
batch_size = run.config['batch_size']
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

# 3. Inizializzazione del Modello
weights = Swin3D_T_Weights.DEFAULT
model = swin3d_t(weights=weights)

# Congela tutti i pesi estrattori di feature
#for param in model.parameters():
    #param.requires_grad = False

num_features = model.head.in_features
model.head = nn.Sequential(
    #torch.nn.Dropout(p=run.config['dropout']),
    nn.Linear(num_features, run.config['output_classes'])
)

model = model.to(device)

# 4. Funzione di Loss e Ottimizzatore (Con LR Differenziato)
criterion = nn.CrossEntropyLoss()

# Assegniamo un LR intero alla head nuova, e un LR 10 volte più piccolo alla backbone pre-addestrata
base_lr = run.config['learning_rate']
optimizer = optim.AdamW([
    {'params': model.features.parameters(), 'lr': base_lr * 0.1},
    {'params': model.head.parameters(), 'lr': base_lr}
], weight_decay=run.config['weight_decay'])

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)

# 5. Loop di Addestramento
num_epochs = run.config['epoches']

for epoch in range(num_epochs):
    # --- FASE DI TRAINING ---
    #model.eval()
    #model.head.train()
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        # Corretto inputs.size in inputs.shape per una corretta visualizzazione
        if batch_idx == 0 and epoch == 0:
            print("Input dimension: ", inputs.shape)
            print("Targets: ", targets)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        loss.backward()
        
        # AGGIUNTA FONDAMENTALE: Gradient Clipping per prevenire l'esplosione numerica
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total_train += targets.size(0)
        correct_train += (predicted == targets).sum().item()
        
    print(f"Training step of epoch {epoch} completed!")
    train_acc = correct_train / total_train
    train_loss = running_loss / total_train
    run.log({'train_loss': train_loss})
    run.log({'train_acc': train_acc})
    
    # --- FASE DI VALIDAZIONE ---
    model.eval()
    val_loss = 0.0
    correct_val = 0
    total_val = 0
    
    # Lista per tracciare cosa sta effettivamente predicendo il modello
    val_preds_list = [] 

    print(f"Starting validation step of epoch {epoch}!")
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            val_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total_val += targets.size(0)
            correct_val += (predicted == targets).sum().item()
            
            # Salviamo le predizioni
            val_preds_list.extend(predicted.cpu().numpy())

    val_acc = correct_val / total_val
    val_loss /= total_val
    run.log({'val_loss': val_loss})
    run.log({'val_acc': val_acc})

    scheduler.step(val_loss)

    # Diagnostica: Controlla se il modello prevede solo 0 o solo 1
    unique_preds, counts = np.unique(val_preds_list, return_counts=True)
    pred_distribution = dict(zip(unique_preds, counts))

    print(f"Epoch [{epoch+1:02d}/{num_epochs}] "
          f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f}")
    print(f"-> Distribuzione Predizioni Val: {pred_distribution}")

# Salvataggio
os.makedirs(checkpoint_dir, exist_ok=True) # Assicuriamoci che la cartella esista
torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'swin_ireye4task.pth'))
print("Training completed!")