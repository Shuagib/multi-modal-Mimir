import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, out_dim, target_norm_scale, out_tokens):
        super().__init__()
        # self.layer1 = nn.Linear(in_features=in_dim, out_features=hidden_dim, bias=False)
        # self.layer2 = nn.Linear(in_features=hidden_dim, out_features=out_dim)
        self.pixel_unshuffle = nn.PixelUnshuffle(4)
        self.layer1 = nn.Linear(in_features=12288, out_features=2048, bias=False)
        self.layer2 = nn.Linear(in_features=2048, out_features=out_dim)

        #self.layer1 = nn.Linear(in_features=in_dim, out_features=hidden_dim)
        #self.layer2 = nn.Linear(in_features=hidden_dim, out_features=out_dim, bias=False)
        self.act = nn.GELU()
        self.norm = nn.RMSNorm(out_dim)
        self.target_norm_scale = target_norm_scale

    def forward(self, x):
        # Assert dim:
        assert x.shape[1:] == (256, 768), f"expected [B, 256, 768], got {list(x.shape)}"
        # Fixing input to be [B, 16, 12288]:
        x = torch.reshape(x, (-1, 16, 16, 768)).permute(0, 3, 1, 2) # Make the [B, 256, 768] -> [B, 16, 16, 768] -> [B, 768, 16, 16] for pixel unshuffle and move the channel dimension in front
        x = self.pixel_unshuffle(x) # Shuffle so [B, 768, 16, 16] -> [B, 12288, 4, 4]
        x = x.permute(0, 2, 3, 1).flatten(1,2) # First permute [B, 12288, 4, 4] -> [B, 4, 4, 12288] then flatten -> [B, 16, 12288]
        
        # Make emb dim from 12288 -> 1536
        x = self.layer1(x)
        x = self.act(x)
        x = self.layer2(x)
        if self.norm is not None:
            x = self.norm(x) * self.target_norm_scale
        return x # norm(l2(act(f1(x))))
