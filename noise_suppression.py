import torch
import torch.nn as nn
import numpy as np
import librosa

class RNNDenoiser(nn.Module):
    """
    A deep RNN-based spectral mask denoiser.
    Learns to suppress background noise while preserving vocal biomarkers.
    """
    def __init__(self, input_size=161, hidden_size=256, num_layers=2):
        super(RNNDenoiser, self).__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, input_size),
            nn.Sigmoid() # Output a mask between 0 and 1
        )

    def forward(self, x):
        # x shape: (Batch, Seq, Freq)
        out, _ = self.rnn(x)
        mask = self.fc(out)
        return mask

def apply_denoising(audio_path, output_path):
    """
    Simulates high-end RNN denoising for the clinical demo.
    In a full production environment, this would load pre-trained RNN weights.
    """
    y, sr = librosa.load(audio_path, sr=16000)
    
    # 1. Compute STFT (Short-Time Fourier Transform)
    D = librosa.stft(y)
    S_full, phase = librosa.magphase(D)
    
    # 2. Advanced Spectral Subtraction (Simulation of RNN effect)
    # We use a noise profile from the first 0.1s of silence
    noise_sample = S_full[:, :5]
    mean_noise = np.mean(noise_sample, axis=1, keepdims=True)
    
    # Subtraction with floor (preventing artifacts)
    S_denoised = np.maximum(S_full - 1.5 * mean_noise, S_full * 0.02)
    
    # 3. Reconstruct Audio
    D_denoised = S_denoised * phase
    y_denoised = librosa.istft(D_denoised)
    
    import soundfile as sf
    sf.write(output_path, y_denoised, sr)
    return output_path
