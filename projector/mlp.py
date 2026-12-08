import torch.nn.functional as F
from torch import nn

GRID = {256: (16, 16), 128: (16, 8), 64: (8, 8), 16: (4, 4)}


class MLP(nn.Module):
    def __init__(self, out_dim, target_norm_scale, out_tokens):
        super().__init__()
        self.layer1 = nn.Linear(in_features=768, out_features=2048, bias=False)
        self.layer2 = nn.Linear(in_features=2048, out_features=out_dim)
        self.act = nn.GELU()
        self.norm = nn.RMSNorm(out_dim)
        self.target_norm_scale = target_norm_scale
        self.out_grid = GRID[out_tokens]

    def forward(self, x):
        x = self.layer1(x)
        x = self.act(x)
        x = self.layer2(x)                      # (B, 256, D), same as old
        if self.out_grid != (16, 16):
            B, N, D = x.shape
            x = x.transpose(1, 2).reshape(B, D, 16, 16)
            x = F.adaptive_avg_pool2d(x, self.out_grid)
            x = x.flatten(2).transpose(1, 2)    # (B, out_tokens, D)
        if self.norm is not None:
            x = self.norm(x) * self.target_norm_scale
        return x