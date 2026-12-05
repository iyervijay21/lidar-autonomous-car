"""Vision Transformer over voxelized LiDAR.

The voxel grid (2, Z, X, Y) is cut into columns of 10 x 10 voxels covering
the full height. Each column (1 m x 1 m on the ground) becomes one token, so a
100 x 100 x 20 grid gives 100 tokens. Self-attention lets every cell see the
whole scene, and a head classifies each cell as free / car / pedestrian / cone.
"""
from __future__ import annotations

import torch
from torch import nn

from .config import ModelConfig, VoxelConfig


class VoxelViT(nn.Module):
    def __init__(self, mcfg: ModelConfig = ModelConfig(), vcfg: VoxelConfig = VoxelConfig()):
        super().__init__()
        gx, gy, gz = vcfg.grid
        if gx % mcfg.patch or gy % mcfg.patch:
            raise ValueError("grid must be divisible by the patch size")
        self.mcfg = mcfg
        self.cells = (gx // mcfg.patch, gy // mcfg.patch)
        token_dim = mcfg.in_features * gz * mcfg.patch * mcfg.patch
        self.embed = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, mcfg.embed_dim))
        self.pos = nn.Parameter(torch.zeros(1, self.cells[0] * self.cells[1], mcfg.embed_dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=mcfg.embed_dim, nhead=mcfg.heads, dim_feedforward=int(mcfg.embed_dim * mcfg.mlp_ratio),
            dropout=mcfg.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=mcfg.layers)
        self.norm = nn.LayerNorm(mcfg.embed_dim)
        self.head = nn.Linear(mcfg.embed_dim, mcfg.num_classes)

    def tokenize(self, voxels: torch.Tensor) -> torch.Tensor:
        """(B, C, Z, X, Y) -> (B, cells_x * cells_y, C * Z * p * p)."""
        b, c, z, x, y = voxels.shape
        p = self.mcfg.patch
        t = voxels.reshape(b, c, z, x // p, p, y // p, p)
        t = t.permute(0, 3, 5, 1, 2, 4, 6)  # B, cx, cy, C, Z, p, p
        return t.reshape(b, (x // p) * (y // p), c * z * p * p)

    def forward(self, voxels: torch.Tensor) -> torch.Tensor:
        """Returns per-cell class logits (B, cells_x, cells_y, num_classes)."""
        tokens = self.embed(self.tokenize(voxels)) + self.pos
        logits = self.head(self.norm(self.encoder(tokens)))
        return logits.reshape(voxels.shape[0], *self.cells, -1)
