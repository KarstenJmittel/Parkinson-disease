import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2Config

class Wav2VecParkinsonsDetector(nn.Module):
    """
    Advanced Parkinson's Detector using Pre-trained Wav2Vec 2.0
    
    This model uses Meta's Wav2Vec 2.0 as a 'frozen' feature extractor
    and trains a classification head on top of it.
    """
    def __init__(self, model_name="facebook/wav2vec2-base", num_classes=2, dropout=0.3):
        super().__init__()
        
        # 1. Load Pre-trained Wav2Vec 2.0
        print(f"Loading pre-trained Wav2Vec model: {model_name}...")
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name, use_safetensors=True)
        
        # Freeze the entire Wav2Vec2 base model
        for param in self.wav2vec2.parameters():
            param.requires_grad = False
        
        # 2. Classification Head
        # Wav2Vec2 base has a hidden size of 768
        self.classifier = nn.Sequential(
            nn.Linear(1536, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        """
        Args:
            x: (Batch, Audio_Length) - Raw waveform sampled at 16kHz
        """
        # x shape: (B, T)
        outputs = self.wav2vec2(x)
        
        # Use the hidden state of the last layer
        # last_hidden_state: (B, T', 768)
        # We perform Global Average Pooling over time
        hidden_states = outputs.last_hidden_state
        mean_pooled = torch.mean(hidden_states, dim=1)
        max_pooled, _ = torch.max(hidden_states, dim=1)
        pooled_output = torch.cat((mean_pooled, max_pooled), dim=1) # (B, 1536)
        
        logits = self.classifier(pooled_output)
        return logits, None # Returning None for attention_weights to match old API

if __name__ == "__main__":
    # Test with dummy data
    model = Wav2VecParkinsonsDetector()
    dummy_input = torch.randn(1, 16000) # 1 second of audio at 16kHz
    logits, _ = model(dummy_input)
    print("Output logits shape:", logits.shape)
