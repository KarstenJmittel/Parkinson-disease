"""
Inference — predict Parkinson's disease from a .wav file or synthetic test signal.

Usage:
    python infer.py                                     # synthetic test
    python infer.py --audio_path sample.wav
    python infer.py --audio_path sample.wav --checkpoint checkpoints/best_model.pth
"""

import argparse
import os

import numpy as np
import torch

from model import ParkinsonsDetector
from dataset import load_audio, audio_to_logmel

LABELS = {0: "✅  Healthy", 1: "⚠️   Parkinson's Detected"}


def load_model(checkpoint_path: str, device: torch.device) -> ParkinsonsDetector:
    model = ParkinsonsDetector().to(device)
    if checkpoint_path and os.path.isfile(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"✅ Loaded checkpoint from: {checkpoint_path}")
    else:
        print("ℹ️  No checkpoint provided — using untrained weights (demo mode).")
    model.eval()
    return model


def predict(model, spec_tensor: torch.Tensor, device: torch.device):
    spec_tensor = spec_tensor.unsqueeze(0).to(device)   # add batch dim
    with torch.no_grad():
        logits, attn_weights = model(spec_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        pred_class = probs.argmax()
    return pred_class, probs, attn_weights.squeeze(0).cpu().numpy()


def generate_synthetic_test(n_mels=64, max_frames=128, label=1):
    """Generate a synthetic spectrogram for quick testing."""
    rng = np.random.RandomState(99)
    spec = rng.randn(1, n_mels, max_frames).astype(np.float32)
    if label == 1:
        spec[:, :10, :] += 1.5 * rng.randn(1, 10, max_frames).astype(np.float32)
    return torch.tensor(spec)


def run_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)

    if args.audio_path and os.path.isfile(args.audio_path):
        print(f"\n🎙️  Loading audio: {args.audio_path}")
        waveform, sr = load_audio(args.audio_path)
        spec = audio_to_logmel(waveform, sr=sr, n_mels=64, max_frames=128)
        spec_tensor = torch.tensor(spec)
        print(f"   Duration : {len(waveform)/sr:.2f}s  |  SR: {sr}Hz")
    else:
        print("\n🧪 No audio file provided — running on synthetic test signal.")
        spec_tensor = generate_synthetic_test(label=1)

    pred_class, probs, attn = predict(model, spec_tensor, device)

    print("\n" + "═" * 45)
    print("         PREDICTION RESULT")
    print("═" * 45)
    print(f"  Prediction : {LABELS[pred_class]}")
    print(f"  Confidence :")
    print(f"    Healthy      : {probs[0]*100:.1f}%")
    print(f"    Parkinson's  : {probs[1]*100:.1f}%")
    print("═" * 45)

    # Attention summary — top 5 most attended time frames
    attn_flat = attn.flatten()
    top_frames = np.argsort(attn_flat)[-5:][::-1]
    print(f"\n🔍 Top attended frames (out of {len(attn_flat)}): {top_frames.tolist()}")
    print("   (Higher attention = model focused more on this speech segment)\n")

    return pred_class, probs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parkinson's Disease Inference")
    parser.add_argument("--audio_path",  type=str, default=None,
                        help="Path to .wav file")
    parser.add_argument("--checkpoint",  type=str, default="checkpoints/best_model.pth",
                        help="Path to trained model checkpoint")
    args = parser.parse_args()
    run_inference(args)
