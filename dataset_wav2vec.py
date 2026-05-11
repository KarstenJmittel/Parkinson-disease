import os
import torch
import numpy as np
import librosa
from torch.utils.data import Dataset, DataLoader

def load_audio_wav2vec(path, target_sr=16000, max_duration=10):
    """Loads and standardizes audio for Wav2Vec 2.0 (16kHz)."""
    try:
        # Load audio
        y, sr = librosa.load(path, sr=target_sr)
        
        # Trim silence
        y, _ = librosa.effects.trim(y, top_db=25)
        
        # Ensure fixed length (e.g., 10 seconds)
        max_samples = target_sr * max_duration
        if len(y) > max_samples:
            y = y[:max_samples]
        else:
            # Zero pad if too short
            y = np.pad(y, (0, max_samples - len(y)))
            
        # Normalize (Crucial for Wav2Vec 2.0)
        y = (y - y.mean()) / (y.std() + 1e-5)
        
        return y.astype(np.float32)
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return np.zeros(target_sr * max_duration, dtype=np.float32)

class Wav2VecSpeechDataset(Dataset):
    LABEL_MAP = {"healthy": 0, "parkinsons": 1}

    def __init__(self, data_root, target_sr=16000, train=False):
        self.samples = []
        self.target_sr = target_sr
        self.train = train

        for class_name, label in self.LABEL_MAP.items():
            folder = os.path.join(data_root, class_name)
            if os.path.isdir(folder):
                for fname in os.listdir(folder):
                    if fname.lower().endswith(".wav"):
                        self.samples.append((os.path.join(folder, fname), label))
                        
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        audio = load_audio_wav2vec(path, target_sr=self.target_sr)
        
        # Simple noise augmentation for training
        if self.train and np.random.random() < 0.5:
            noise = np.random.randn(len(audio))
            audio = audio + 0.002 * noise
            
        return torch.tensor(audio), torch.tensor(label, dtype=torch.long)

def get_wav2vec_dataloaders(data_root, batch_size=4, val_split=0.2):
    dataset = Wav2VecSpeechDataset(data_root, train=True)
    
    num_total = len(dataset)
    num_val = int(num_total * val_split)
    num_train = num_total - num_val
    
    indices = torch.randperm(num_total, generator=torch.Generator().manual_seed(42)).tolist()
    train_indices = indices[:num_train]
    val_indices = indices[num_train:]
    
    train_ds = Wav2VecSpeechDataset(data_root, train=True)
    train_ds.samples = [dataset.samples[i] for i in train_indices]
    
    val_ds = Wav2VecSpeechDataset(data_root, train=False)
    val_ds.samples = [dataset.samples[i] for i in val_indices]
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader
