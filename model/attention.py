import torch
import torch.nn as nn

class Attention(nn.Module):
    def __init__(self, dim=128):
        super().__init__()

        self.scale = dim ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        scores = (q @ k.transpose(-2, -1)) * self.scale

        T = x.size(1)
        mask = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()

        scores = scores.masked_fill(~mask, float("-inf"))
        weights = scores.softmax(dim=-1)

        return weights @ v