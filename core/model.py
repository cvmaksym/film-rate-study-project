"""Neural network architecture (MLP: 10,000 -> 128 -> 32 -> 1)."""
import torch.nn as nn

from core.config import VOCAB_SIZE


class RatingMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(VOCAB_SIZE, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)
