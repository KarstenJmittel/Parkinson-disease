import os
import librosa
import numpy as np
import soundfile as sf
import random
from tqdm import tqdm

DATA_DIR = "data"
AUGMENT_MULTIPLIER = 5  # For each file, we create 5 new ones

def augment_and_save(file_path, label_dir):
    """Generates augmented versions of a single audio file and saves them."""
    try:
        y, sr = librosa.load(file_path, sr=22050)
        base_name = os.path.basename(file_path).replace(".wav", "")
        
        # 1. Pitch Shift Up
        y_pitch_up = librosa.effects.pitch_shift(y, sr=sr, n_steps=2)
        sf.write(os.path.join(label_dir, f"{base_name}_aug_pitch_up.wav"), y_pitch_up, sr)
        
        # 2. Pitch Shift Down
        y_pitch_down = librosa.effects.pitch_shift(y, sr=sr, n_steps=-2)
        sf.write(os.path.join(label_dir, f"{base_name}_aug_pitch_down.wav"), y_pitch_down, sr)
        
        # 3. Time Stretch Fast
        y_fast = librosa.effects.time_stretch(y, rate=1.1)
        sf.write(os.path.join(label_dir, f"{base_name}_aug_fast.wav"), y_fast, sr)
        
        # 4. Time Stretch Slow
        y_slow = librosa.effects.time_stretch(y, rate=0.9)
        sf.write(os.path.join(label_dir, f"{base_name}_aug_slow.wav"), y_slow, sr)
        
        # 5. Add White Noise
        noise = np.random.randn(len(y))
        y_noise = y + 0.005 * noise
        sf.write(os.path.join(label_dir, f"{base_name}_aug_noise.wav"), y_noise, sr)
        
    except Exception as e:
        print(f"Failed to augment {file_path}: {e}")

def main():
    print(f"Starting Data Augmentation Engine...")
    print(f"Multiplying dataset by {AUGMENT_MULTIPLIER}x...\n")
    
    for label in ["healthy", "parkinsons"]:
        label_dir = os.path.join(DATA_DIR, label)
        if not os.path.exists(label_dir):
            continue
            
        files = [f for f in os.listdir(label_dir) if f.endswith(".wav") and not "_aug_" in f]
        print(f"Processing {len(files)} original files in '{label}'...")
        
        for f in tqdm(files, desc=f"Augmenting {label}"):
            augment_and_save(os.path.join(label_dir, f), label_dir)
            
    print("\n✅ Dataset expansion complete! You can now re-run train.py.")

if __name__ == "__main__":
    main()
