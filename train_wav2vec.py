import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

from model_wav2vec import Wav2VecParkinsonsDetector
from dataset_wav2vec import get_wav2vec_dataloaders

def train_wav2vec():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Hyperparameters
    epochs = 30
    batch_size = 4
    learning_rate = 1e-4
    
    # 1. Load Data
    print("\n--- Loading Data ---")
    train_loader, val_loader = get_wav2vec_dataloaders("data", batch_size=batch_size)
    print(f"Loaded {len(train_loader.dataset)} training and {len(val_loader.dataset)} validation samples.")
    
    # 2. Initialize Model
    model = Wav2VecParkinsonsDetector().to(device)
    
    # NEW: Resume from previous best if it exists
    W2V_CHECKPOINT = os.path.join("checkpoints", "best_wav2vec.pth")
    LAST_CHECKPOINT = os.path.join("checkpoints", "last_session_wav2vec.pth")
    
    if os.path.exists(LAST_CHECKPOINT):
        print(f"♻️ Resuming from SAFETY SAVE: {LAST_CHECKPOINT}")
        model.load_state_dict(torch.load(LAST_CHECKPOINT, map_location=device, weights_only=False))
    elif os.path.exists(W2V_CHECKPOINT):
        print(f"♻️ Resuming from BEST checkpoint: {W2V_CHECKPOINT}")
        model.load_state_dict(torch.load(W2V_CHECKPOINT, map_location=device, weights_only=False))
    
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0
    os.makedirs("checkpoints", exist_ok=True)
    
    # Quick Initial Validation Check
    print("--- Verifying Initial Accuracy ---")
    model.eval()
    init_correct = 0
    init_total = 0
    with torch.no_grad():
        for audios, labels in val_loader:
            audios, labels = audios.to(device).float(), labels.to(device)
            logits, _ = model(audios)
            _, predicted = logits.max(1)
            init_total += labels.size(0)
            init_correct += predicted.eq(labels).sum().item()
    best_val_acc = 100 * init_correct / init_total
    print(f"Initial Validation Accuracy: {best_val_acc:.2f}%")
    
    print("\n--- Starting Wav2Vec 2.0 Training ---")
    model.float() # Force model to float32
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for audios, labels in pbar:
            audios = audios.to(device).float() # Force input to float32
            labels = labels.to(device)
            
            optimizer.zero_grad()
            logits, _ = model(audios)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({"Loss": f"{train_loss/(pbar.n+1):.4f}", "Acc": f"{100*correct/total:.2f}%"})
            
            # 💾 Safety Save: Save every 20 batches in case of crash/close
            if (pbar.n + 1) % 20 == 0:
                torch.save(model.state_dict(), os.path.join("checkpoints", "last_session_wav2vec.pth"))
            
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for audios, labels in val_loader:
                audios = audios.to(device).float()
                labels = labels.to(device)
                logits, _ = model(audios)
                _, predicted = logits.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        print(f"Epoch {epoch+1} | Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join("checkpoints", "best_wav2vec.pth"))
            print("Saved new best model!")

    print(f"\nTraining Complete! Best Val Acc: {best_val_acc:.2f}%")

if __name__ == "__main__":
    train_wav2vec()
