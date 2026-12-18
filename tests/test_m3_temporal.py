"""M3 temporal model: shapes, strict causality, tiling (CPU, random features, no download)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.temporal.m3 import (H, N_TILES, TILE, W, M3, causal_windows, frame_score, frame_to_tiles, m3_loss,
                             predict)


def test_causal_windows_never_look_ahead_or_cross_sequences():
    seq = ["a", "a", "a", "b", "b"]
    w = causal_windows(seq, 3).numpy()
    assert w.tolist() == [[0, 0, 0], [0, 0, 1], [0, 1, 2], [3, 3, 3], [3, 3, 4]]
    assert (w <= np.arange(len(seq))[:, None]).all()


def test_model_shapes_with_and_without_differences():
    for diff in (True, False):
        m = M3(T=5, diff=diff, d=32, dim=16)
        img, tiles = m(torch.randn(2, 5, N_TILES, 16))
        assert img.shape == (2,) and tiles.shape == (2, N_TILES)
        s = frame_score(img, tiles)
        assert ((s >= 0) & (s <= 1)).all()
        m3_loss(img, tiles, torch.tensor([0.0, 1.0])).backward()


def test_scores_are_strictly_online():
    torch.manual_seed(0)
    m = M3(T=3, diff=True, d=32, dim=16)
    feats = torch.randn(6, N_TILES, 16)
    seq = ["s"] * 6
    before = predict(m, feats, seq)
    feats[4:] = torch.randn(2, N_TILES, 16)          # change the FUTURE frames only
    after = predict(m, feats, seq)
    np.testing.assert_allclose(before[:4], after[:4], rtol=1e-5, atol=1e-6)
    assert not np.allclose(before[4:], after[4:])


def test_frame_to_tiles_grid_and_order():
    frame = torch.zeros(1, 3, H, W)
    frame[0, :, TILE:2 * TILE, 0:TILE] = 1.0          # second row, first column -> tile index 6
    tiles = frame_to_tiles(frame)
    assert tiles.shape == (N_TILES, 3, TILE, TILE)
    assert tiles.sum(dim=(1, 2, 3)).nonzero().flatten().tolist() == [W // TILE]
    with pytest.raises(ValueError):
        frame_to_tiles(torch.zeros(1, 3, 100, 100))
