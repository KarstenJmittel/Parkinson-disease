import librosa
import json
import os

def export_filters():
    mels = librosa.filters.mel(sr=22050, n_fft=1024, n_mels=64)
    out_path = os.path.join("static", "models", "mel_filters.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(mels.tolist(), f)
    
    print(f"✅ Exported Mel filters to {out_path} (UTF-8)")

if __name__ == "__main__":
    export_filters()
