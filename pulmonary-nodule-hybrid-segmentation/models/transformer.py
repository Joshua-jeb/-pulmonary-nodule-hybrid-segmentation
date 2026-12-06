"""Transformer block extracted from train_new_note.ipynb (cell 2)."""
import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    def __init__(self, dim=448, num_heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )

    def forward(self, x):
        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        normalized = self.norm1(tokens)
        attended, _ = self.attn(
            normalized, normalized, normalized, need_weights=False
        )
        tokens = tokens + attended
        tokens = tokens + self.ff(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape(
            batch, channels, height, width
        )
