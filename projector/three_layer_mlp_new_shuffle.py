import torch
from torch import nn

GRID = {256: (16, 16), 128: (16, 8), 64: (8, 8), 16: (4, 4)}


class MLP(nn.Module):
    """Merge neighbouring SigLIP patches into bigger patches (concat, not mean), then project."""

    def __init__(self, out_dim, target_norm_scale, out_tokens, in_dim=768, grid=16):
        super().__init__()
        gh, gw = GRID[out_tokens]
        self.grid, self.gh, self.gw = grid, gh, gw
        self.kh, self.kw = grid // gh, grid // gw          # patches merged per token: kh x kw
        self.layer1 = nn.Linear(in_dim * self.kh * self.kw, 8192, bias=False)
        self.layer2 = nn.Linear(8192, 2048, bias=False)
        # self.layer1 = nn.Linear(in_dim * self.kh * self.kw, 8192, bias=False) <- prøv den her johannes

        self.layer3 = nn.Linear(2048, out_dim)
        self.act = nn.GELU()
        self.norm = nn.RMSNorm(out_dim)
        self.target_norm_scale = target_norm_scale

    def merge(self, x):                                    # (B, 256, C) -> (B, gh*gw, kh*kw*C)
        B, N, C = x.shape
        x = x.view(B, self.gh, self.kh, self.gw, self.kw, C)
        x = x.permute(0, 1, 3, 2, 4, 5)                    # (B, gh, gw, kh, kw, C)
        return x.reshape(B, self.gh * self.gw, self.kh * self.kw * C)

    def forward(self, x):
        x = self.merge(x)
        x = self.layer3(self.act(self.layer2(self.act(self.layer1(x)))))
        return self.norm(x) * self.target_norm_scale