import torch
from dataset_wav2vec import get_wav2vec_dataloaders
from model_wav2vec import Wav2VecParkinsonsDetector
import os

def test_acc():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing on {device}...")
    
    _, val_loader = get_wav2vec_dataloaders("data", batch_size=4)
    
    model = Wav2VecParkinsonsDetector().to(device)
    checkpoint_path = os.path.join("checkpoints", "best_wav2vec.pth")
    
    if not os.path.exists(checkpoint_path):
        print("❌ No checkpoint found.")
        return
        
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=False))
    model.eval()
    
    correct = 0
    total = 0
    with torch.no_grad():
        for audios, labels in val_loader:
            audios, labels = audios.to(device).float(), labels.to(device)
            logits, _ = model(audios)
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
    print(f"SUCCESS Accuracy: {100 * correct / total:.2f}% ({correct}/{total})")

if __name__ == "__main__":
    test_acc()
