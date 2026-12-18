"""M3: spatio-temporal smoke detector, SmokeyNet-style (light), as trained in notebooks/06 (emberwatch-m3-temporal).

Pipeline (cahier des charges, M3):
1. Each frame is resized to 1536x1024 and cut into a 6x4 grid of 256 px tiles.
2. A frozen ImageNet CNN (EfficientNet-B0, timm) turns each tile into a 1280-d vector. Features are computed once
   and cached, so training the temporal head is cheap.
3. For each frame t, the model only sees frames <= t of the same sequence (strictly online): the last T frames,
   optionally with frame differences (what changed since the previous frame).
4. A GRU summarises time per tile; a small transformer over the 24 tiles (+ a CLS token, ViT-like) adds global context.
5. Two heads: one score for the whole image, one per tile (where the smoke is). Frame score = mean of the image
   probability and of the most suspicious tile.

Status (report section 13.11): M3 v1 overfits; test F1 0.73 vs 0.826 for M2 (retained). This module keeps the
architecture reusable and tested; the API does not use it.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

W, H, TILE = 1536, 1024, 256
GRID_X, GRID_Y = W // TILE, H // TILE
N_TILES = GRID_X * GRID_Y            # 24
FEATURE_DIM = 1280                   # EfficientNet-B0 pooled features
BACKBONE = "efficientnet_b0"


def frame_to_tiles(frame: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) image batch -> (B * N_TILES, 3, TILE, TILE), row-major tile order."""
    b = frame.shape[0]
    if frame.shape[-2:] != (H, W):
        raise ValueError(f"expected frames of {H}x{W}, got {tuple(frame.shape[-2:])}")
    tiles = frame.unfold(2, TILE, TILE).unfold(3, TILE, TILE)          # B, 3, GY, GX, TILE, TILE
    return tiles.permute(0, 2, 3, 1, 4, 5).reshape(b * N_TILES, 3, TILE, TILE)


class TileFeatureExtractor:
    """Frozen ImageNet backbone applied tile by tile (timm is imported only when this class is used)."""

    def __init__(self, backbone: str = BACKBONE, device: str = "cpu", pretrained: bool = True):
        import timm

        self.device = device
        self.model = timm.create_model(backbone, pretrained=pretrained, num_classes=0).eval().to(device)
        cfg = self.model.pretrained_cfg
        self.mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor(cfg["std"]).view(1, 3, 1, 1).to(device)
        self.dim = self.model.num_features

    @torch.no_grad()
    def __call__(self, frames_uint8: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) uint8 frames -> (B, N_TILES, dim) float features."""
        x = frames_uint8.to(self.device).float() / 255
        f = self.model((frame_to_tiles(x) - self.mean) / self.std)
        return f.view(len(x), N_TILES, -1)


def causal_windows(sequence_ids, T: int) -> torch.Tensor:
    """For each frame (rows sorted by sequence then time), the indices of itself and its T-1 previous frames
    in the SAME sequence. At the start of a sequence the first frame is repeated. Never looks ahead."""
    seq = np.asarray(sequence_ids)
    w = np.zeros((len(seq), T), dtype=np.int64)
    start = 0
    for i in range(1, len(seq) + 1):
        if i == len(seq) or seq[i] != seq[start]:
            ix = np.arange(start, i)
            for j in range(len(ix)):
                w[ix[j]] = ix[np.clip(np.arange(j - T + 1, j + 1), 0, None)]
            start = i
    return torch.from_numpy(w)


class M3(nn.Module):
    """Per tile: projection (+ frame differences) -> GRU over T frames; then transformer over tiles -> heads."""

    def __init__(self, T: int = 5, diff: bool = True, d: int = 256, dim: int = FEATURE_DIM, n_tiles: int = N_TILES):
        super().__init__()
        self.T, self.diff = T, diff
        in_dim = dim * (2 if diff else 1)
        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d), nn.GELU())
        self.temporal = nn.GRU(d, d, batch_first=True)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, n_tiles + 1, d) * 0.02)
        self.spatial = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True), 2)
        self.img_head = nn.Linear(d, 1)
        self.tile_head = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T, tiles, dim) -> image logits (B,), tile logits (B, tiles)."""
        if self.diff:
            prev = torch.cat([x[:, :1], x[:, :-1]], 1)
            x = torch.cat([x, x - prev], -1)
        b, t, n, _ = x.shape
        h = self.proj(x).permute(0, 2, 1, 3).reshape(b * n, t, -1)
        h = self.temporal(h)[1][-1].view(b, n, -1)
        h = self.spatial(torch.cat([self.cls.expand(b, -1, -1), h], 1) + self.pos)
        return self.img_head(h[:, 0]).squeeze(-1), self.tile_head(h[:, 1:]).squeeze(-1)


def frame_score(img_logits: torch.Tensor, tile_logits: torch.Tensor) -> torch.Tensor:
    """Frame score in [0, 1]: mean of the image probability and of the most suspicious tile."""
    return 0.5 * (torch.sigmoid(img_logits) + torch.sigmoid(tile_logits.max(1).values))


def m3_loss(img_logits: torch.Tensor, tile_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Image BCE + 0.5 x BCE on the most suspicious tile (only frame-level labels exist in FIgLib)."""
    return (F.binary_cross_entropy_with_logits(img_logits, target)
            + 0.5 * F.binary_cross_entropy_with_logits(tile_logits.max(1).values, target))


@torch.no_grad()
def predict(model: M3, features: torch.Tensor, sequence_ids, batch_size: int = 256, device: str = "cpu") -> np.ndarray:
    """Scores for every frame of cached features (N, tiles, dim), using causal windows of model.T frames."""
    model.eval()
    w = causal_windows(sequence_ids, model.T)
    out = []
    for i in range(0, len(w), batch_size):
        x = features[w[i:i + batch_size]].to(device).float()
        out.append(frame_score(*model(x)).cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)
