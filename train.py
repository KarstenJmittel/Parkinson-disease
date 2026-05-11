import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

from model import ParkinsonsDetector
from dataset import get_dataloaders

def train():
    # 1. Setup device and hyperparameters
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    epochs = 50
    batch_size = 16
    learning_rate = 1e-4

    # 2. Get DataLoaders (Using the newly inserted real dataset)
    print("\n--- Loading Data ---")
    train_loader, val_loader = get_dataloaders(
        data_root="data", 
        batch_size=batch_size
    )

    # 3. Initialize Model
    print("\n--- Initializing Model ---")
    model = ParkinsonsDetector().to(device)
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # Create checkpoints directory
    os.makedirs("checkpoints", exist_ok=True)
    best_val_acc = 0.0

    print("\n--- Starting Training ---")
    for epoch in range(1, epochs + 1):
        # --- TRAINING PHASE ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for inputs, targets in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]"):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            logits, _ = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)
            _, predicted = logits.max(1)
            train_total += targets.size(0)
            train_correct += predicted.eq(targets).sum().item()

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = 100. * train_correct / train_total

        # --- VALIDATION PHASE ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                logits, _ = model(inputs)
                loss = criterion(logits, targets)

                val_loss += loss.item() * inputs.size(0)
                _, predicted = logits.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = 100. * val_correct / val_total

        print(f"Epoch {epoch} | Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.2f}% | Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.2f}%")

        # Save checkpoint if validation accuracy improved
        if epoch_val_acc >= best_val_acc:
            best_val_acc = epoch_val_acc
            checkpoint = {
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'val_acc': best_val_acc
            }
            torch.save(checkpoint, os.path.join("checkpoints", "best_model.pth"))
            print("Saved new best model checkpoint!")

    print("\nTraining Complete!")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print("The model weights have been saved to 'checkpoints/best_model.pth'")

if __name__ == "__main__":
    train()
