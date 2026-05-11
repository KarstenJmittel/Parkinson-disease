"""
CNN-BiLSTM Framework for Early Parkinson's Disease Detection
Architecture: CNN (spectral) → Transformer Encoder (long-range) → BiLSTM (temporal) → Attention → Classifier
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
# 1. CNN Feature Extractor (spectral features)
# ─────────────────────────────────────────────
class CNNFeatureExtractor(nn.Module):
    """Extracts local spectral features from Log-Mel Spectrogram."""

    def __init__(self, in_channels=1, out_channels=64):
        super().__init__()
        self.conv_block = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Dropout2d(0.25),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Dropout2d(0.25),

            # Block 3
            nn.Conv2d(64, out_channels, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, None)),   # collapse freq axis → (B, C, 1, T)
        )

    def forward(self, x):
        # x: (B, 1, freq, time)
        out = self.conv_block(x)          # (B, C, 1, T')
        out = out.squeeze(2)              # (B, C, T')
        out = out.permute(0, 2, 1)        # (B, T', C)  — sequence-first for LSTM
        return out


# ─────────────────────────────────────────────
# 2. Transformer Encoder (long-range patterns)
# ─────────────────────────────────────────────
class TransformerEncoder(nn.Module):
    """Captures long-range temporal dependencies via self-attention."""

    def __init__(self, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        # x: (B, T, d_model)
        return self.encoder(x)


# ─────────────────────────────────────────────
# 3. BiLSTM Temporal Modeler
# ─────────────────────────────────────────────
class BiLSTMTemporal(nn.Module):
    """Learns bidirectional temporal speech patterns."""

    def __init__(self, input_size=64, hidden_size=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_dim = hidden_size * 2  # bidirectional

    def forward(self, x):
        # x: (B, T, input_size)
        out, _ = self.bilstm(x)          # (B, T, hidden*2)
        return out


# ─────────────────────────────────────────────
# 4. Attention-based Feature Fusion
# ─────────────────────────────────────────────
class AttentionFusion(nn.Module):
    """Soft-attention pooling over time — focuses on discriminative frames."""

    def __init__(self, in_dim):
        super().__init__()
        self.attn = nn.Linear(in_dim, 1)

    def forward(self, x):
        # x: (B, T, in_dim)
        scores = self.attn(x)              # (B, T, 1)
        weights = F.softmax(scores, dim=1) # (B, T, 1)
        context = (weights * x).sum(dim=1) # (B, in_dim)
        return context, weights


# ─────────────────────────────────────────────
# 5. Full CNN-BiLSTM Model
# ─────────────────────────────────────────────
class ParkinsonsDetector(nn.Module):
    """
    End-to-end pipeline:
      Log-Mel Spectrogram → CNN → Transformer → BiLSTM → Attention → Classifier
    """

    def __init__(
        self,
        n_mels: int = 64,
        cnn_out: int = 64,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.cnn = CNNFeatureExtractor(in_channels=1, out_channels=cnn_out)
        self.transformer = TransformerEncoder(
            d_model=cnn_out,
            nhead=transformer_heads,
            num_layers=transformer_layers,
            dropout=dropout,
        )
        self.bilstm = BiLSTMTemporal(
            input_size=cnn_out,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            dropout=dropout,
        )
        self.attention = AttentionFusion(in_dim=self.bilstm.out_dim)

        self.classifier = nn.Sequential(
            nn.Linear(self.bilstm.out_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        """
        Args:
            x: (B, 1, n_mels, time_frames) — Log-Mel spectrogram

        Returns:
            logits: (B, num_classes)
            attention_weights: (B, T, 1)
        """
        feat = self.cnn(x)                        # (B, T', cnn_out)
        feat = self.transformer(feat)              # (B, T', cnn_out)
        feat = self.bilstm(feat)                   # (B, T', lstm_hidden*2)
        context, attn_weights = self.attention(feat)  # (B, lstm_hidden*2)
        logits = self.classifier(context)          # (B, num_classes)
        return logits, attn_weights


# ─────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────
if __name__ == "__main__":
    model = ParkinsonsDetector()
    dummy = torch.randn(4, 1, 64, 128)          # batch=4, 64 mel bins, 128 frames
    logits, attn = model(dummy)
    print("✅ Model output shape :", logits.shape)   # (4, 2)
    print("✅ Attention shape    :", attn.shape)     # (4, T', 1)
    print("✅ Total parameters   :", sum(p.numel() for p in model.parameters()))
