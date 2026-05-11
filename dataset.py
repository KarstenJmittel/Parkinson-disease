"""
Dataset utilities for Parkinson's Disease detection.
Supports:
  - Real .wav audio files (PC-GITA / any labelled dataset)
  - Synthetic demo data (when no real audio is available)
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ─────────────────────────────────────────────
# Audio → Log-Mel Spectrogram pipeline
# ─────────────────────────────────────────────

def load_audio(path: str, target_sr: int = 22050):
    """Load an audio file. Converts to standard WAV internally using imageio_ffmpeg if needed."""
    from scipy.io import wavfile
    import tempfile
    import subprocess
    import os
    
    # Convert to a temporary standard 16-bit PCM wav using ffmpeg
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        
        fd, temp_wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        
        # -y to overwrite, -i for input, -ac 1 for mono, -ar for sample rate
        cmd = [
            ffmpeg_exe, 
            "-y", 
            "-i", path, 
            "-ac", "1", 
            "-ar", str(target_sr), 
            temp_wav
        ]
        
        # run quietly
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        
        # Read the standard wav
        sr, data = wavfile.read(temp_wav)
        
        # Clean up
        try:
            os.remove(temp_wav)
        except Exception:
            pass
            
    except Exception as e:
        print(f"ffmpeg conversion failed: {e}. Falling back to scipy.")
        # Fallback to direct reading if ffmpeg fails
        sr, data = wavfile.read(path)
        if data.ndim > 1:
            data = data.mean(axis=1)

    # 1. Noise Reduction (Simple Spectral Gating)
    if np.abs(data).max() > 0:
        # Simple noise gate: zero out anything below 2% of max volume
        data[np.abs(data) < 0.02 * np.abs(data).max()] = 0
    
    # 2. Voice Activity Detection (VAD) - Trim silence
    # we use librosa's trim for better accuracy
    import librosa
    data, _ = librosa.effects.trim(data, top_db=25) 

    # 3. Resample if fallback was used and sr didn't match
    if sr != target_sr:
        data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        
    return data.astype(np.float32), target_sr


def audio_to_logmel(
    waveform: np.ndarray,
    sr: int = 22050,
    n_mels: int = 64,
    n_fft: int = 1024,
    hop_length: int = 256,
    max_frames: int = 128,
) -> np.ndarray:
    """
    Convert raw waveform → Log-Mel Spectrogram.
    Returns array of shape (1, n_mels, max_frames).
    """
    # STFT
    frame_len = n_fft
    frames = []
    for start in range(0, len(waveform) - frame_len + 1, hop_length):
        frame = waveform[start: start + frame_len] * np.hanning(frame_len)
        frames.append(frame)
    if not frames:
        frames = [np.zeros(frame_len)]
    stft = np.abs(np.fft.rfft(np.stack(frames), axis=1)) ** 2  # (T, F)

    # Mel filterbank (simplified triangular)
    n_fft_bins = n_fft // 2 + 1
    mel_filters = _mel_filterbank(sr, n_fft_bins, n_mels)
    mel_spec = stft @ mel_filters.T                              # (T, n_mels)
    log_mel = np.log(mel_spec + 1e-9).T                          # (n_mels, T)

    # Pad / truncate to fixed length
    T = log_mel.shape[1]
    if T < max_frames:
        log_mel = np.pad(log_mel, ((0, 0), (0, max_frames - T)))
    else:
        log_mel = log_mel[:, :max_frames]

    # Normalize per sample
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-9)
    return log_mel[np.newaxis, ...].astype(np.float32)  # (1, n_mels, max_frames)


def _mel_filterbank(sr, n_fft_bins, n_mels):
    """Build a simple triangular mel filterbank matrix (n_mels, n_fft_bins)."""
    def hz_to_mel(f): return 2595 * np.log10(1 + f / 700)
    def mel_to_hz(m): return 700 * (10 ** (m / 2595) - 1)

    low_hz, high_hz = 0.0, sr / 2
    mel_points = np.linspace(hz_to_mel(low_hz), hz_to_mel(high_hz), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft_bins * 2) * hz_points / sr).astype(int)
    bin_points = np.clip(bin_points, 0, n_fft_bins - 1)

    filters = np.zeros((n_mels, n_fft_bins))
    for m in range(1, n_mels + 1):
        f_m_minus = bin_points[m - 1]
        f_m       = bin_points[m]
        f_m_plus  = bin_points[m + 1]
        for k in range(f_m_minus, f_m + 1):
            if f_m > f_m_minus:
                filters[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus + 1):
            if f_m_plus > f_m:
                filters[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)
    return filters


# ─────────────────────────────────────────────
# Real audio dataset
# ─────────────────────────────────────────────

class SpeechDataset(Dataset):
    """
    Loads .wav files from a directory tree:

        data_root/
            healthy/   *.wav   → label 0
            parkinsons/ *.wav  → label 1
    """

    LABEL_MAP = {"healthy": 0, "parkinsons": 1}

    def __init__(self, data_root: str, n_mels=64, max_frames=128, train=False):
        self.samples = []
        self.n_mels = n_mels
        self.max_frames = max_frames
        self.train = train

        for class_name, label in self.LABEL_MAP.items():
            folder = os.path.join(data_root, class_name)
            if not os.path.isdir(folder):
                continue
            for fname in os.listdir(folder):
                if fname.lower().endswith(".wav"):
                    self.samples.append((os.path.join(folder, fname), label))

        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"No .wav files found under {data_root}. "
                "Expected sub-folders: healthy/ and parkinsons/"
            )

    def augment_audio(self, y):
        """Apply random jitter and noise to waveform."""
        import random
        # 1. Add subtle white noise
        if random.random() < 0.5:
            noise = np.random.randn(len(y))
            y = y + 0.002 * noise
        # 2. Random time shift
        if random.random() < 0.5:
            shift = random.randint(0, 1000)
            y = np.roll(y, shift)
        return y

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        waveform, sr = load_audio(path)
        
        # Apply augmentation for training
        if self.train:
            waveform = self.augment_audio(waveform)
            
        spec = audio_to_logmel(waveform, sr=sr,
                               n_mels=self.n_mels, max_frames=self.max_frames)
        return torch.tensor(spec), torch.tensor(label, dtype=torch.long)


# ─────────────────────────────────────────────
# Synthetic dataset  (demo / CI — no audio files needed)
# ─────────────────────────────────────────────

class SyntheticPDDataset(Dataset):
    """
    Generates synthetic Log-Mel spectrograms for demonstration.

    Parkinson's  samples have added high-freq jitter noise to simulate
    vocal tremor — purely illustrative.
    """

    def __init__(self, num_samples=200, n_mels=64, max_frames=128, seed=42):
        rng = np.random.RandomState(seed)
        self.data = []
        self.labels = []
        for i in range(num_samples):
            label = i % 2                                         # alternating
            spec = rng.randn(1, n_mels, max_frames).astype(np.float32)
            if label == 1:                                        # PD: add jitter
                jitter = 0.5 * rng.randn(1, n_mels, max_frames).astype(np.float32)
                jitter[:, :10, :] *= 3                           # low-freq tremor
                spec += jitter
            self.data.append(torch.tensor(spec))
            self.labels.append(torch.tensor(label, dtype=torch.long))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def get_dataloaders(
    data_root: str = None,
    batch_size: int = 16,
    val_split: float = 0.2,
    n_mels: int = 64,
    max_frames: int = 128,
    num_synthetic: int = 200,
):
    """
    Returns (train_loader, val_loader).
    Uses SyntheticPDDataset if data_root is None or missing.
    """
    if data_root and os.path.isdir(data_root):
        try:
            # We don't use random_split directly because we want different behavior for train/val
            full_dataset = SpeechDataset(data_root, n_mels=n_mels, max_frames=max_frames)
            num_total = len(full_dataset)
            num_val = int(num_total * val_split)
            num_train = num_total - num_val
            
            # Use same seed for reproducibility
            indices = torch.randperm(num_total, generator=torch.Generator().manual_seed(42)).tolist()
            train_indices = indices[:num_train]
            val_indices = indices[num_train:]
            
            from torch.utils.data import Subset
            # Create subsets but wrap them to enable/disable augmentation
            train_ds = SpeechDataset(data_root, n_mels=n_mels, max_frames=max_frames, train=True)
            train_ds.samples = [full_dataset.samples[i] for i in train_indices]
            
            val_ds = SpeechDataset(data_root, n_mels=n_mels, max_frames=max_frames, train=False)
            val_ds.samples = [full_dataset.samples[i] for i in val_indices]
            
            print(f"Loaded {len(train_ds)} train and {len(val_ds)} val real samples.")
        except FileNotFoundError as e:
            print(f"⚠️  {e}\n   Falling back to synthetic data.")
            dataset = SyntheticPDDataset(num_synthetic, n_mels, max_frames)
            val_size = int(len(dataset) * val_split)
            train_size = len(dataset) - val_size
            train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    else:
        print("ℹ️  No data_root provided — using synthetic demo data.")
        dataset = SyntheticPDDataset(num_synthetic, n_mels, max_frames)
        val_size = int(len(dataset) * val_split)
        train_size = len(dataset) - val_size
        train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


if __name__ == "__main__":
    ds = SyntheticPDDataset(num_samples=20)
    x, y = ds[0]
    print("Spec shape :", x.shape)   # (1, 64, 128)
    print("Label      :", y.item())
