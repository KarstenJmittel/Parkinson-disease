import os
import sys
sys.path.insert(0, r"C:\libs")
import torch
import torch.onnx
from model import ParkinsonsDetector

def export_to_onnx():
    # 1. Setup paths
    CHECKPOINT_PATH = os.path.join("checkpoints", "best_model.pth")
    MODEL_DIR = os.path.join("static", "models")
    ONNX_PATH = os.path.join(MODEL_DIR, "parkinsons_model.onnx")

    os.makedirs(MODEL_DIR, exist_ok=True)

    # 2. Load model
    device = torch.device("cpu") # Exporting for CPU/Web
    model = ParkinsonsDetector()
    
    if os.path.isfile(CHECKPOINT_PATH):
        print(f"Loading checkpoint: {CHECKPOINT_PATH}")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(ckpt["model_state"])
    else:
        print("⚠️ No checkpoint found. Exporting untrained model (demo mode).")

    model.eval()

    # 3. Create dummy input (B, 1, n_mels, max_frames)
    # Our model expects (batch, 1, 64, 128)
    dummy_input = torch.randn(1, 1, 64, 128)

    # 4. Export
    print(f"Exporting model to {ONNX_PATH}...")
    
    # We export to a single file by ensuring we don't trigger external data
    torch.onnx.export(
        model,
        dummy_input,
        ONNX_PATH,
        export_params=True,
        opset_version=15, # Opset 15 is very stable for Web
        do_constant_folding=True,
        input_names=['input'],
        output_names=['logits', 'attention_weights'],
        dynamic_axes={'input': {0: 'batch_size'}, 'logits': {0: 'batch_size'}, 'attention_weights': {0: 'batch_size'}}
    )
    
    # Check if a .data file was created and try to merge if it was (though with 3MB it shouldn't)
    if os.path.exists(ONNX_PATH + ".data"):
        print("Merging external data...")
        import onnx
        m = onnx.load(ONNX_PATH)
        onnx.save_model(m, ONNX_PATH, save_as_external_data=False)
        os.remove(ONNX_PATH + ".data")

    print("✅ Export complete! (Single file generated)")

if __name__ == "__main__":
    export_to_onnx()
