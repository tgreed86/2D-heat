from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from input_features import (
    InputFeatureConfig,
    append_position_channels,
    apply_state_minmax_minus1_1,
    count_input_feature_channels,
)


def test_count_input_feature_channels_for_2d_pos() -> None:
    assert count_input_feature_channels(InputFeatureConfig(include_pos=False)) == 0
    assert count_input_feature_channels(InputFeatureConfig(include_pos=True)) == 2


def test_append_position_channels_single_and_batched() -> None:
    n = 6
    pos = torch.stack(
        [
            torch.linspace(0.0, 1.0, n),
            torch.linspace(1.0, 2.0, n),
        ],
        dim=1,
    )

    x_single = torch.randn(n, 1)
    cfg = InputFeatureConfig(include_pos=True)
    out_single = append_position_channels(
        x_state=x_single,
        pos_nodes=pos,
        input_cfg=cfg,
        batch_size=None,
    )
    assert out_single.shape == (n, 3)
    assert torch.allclose(out_single[:, 1:], pos)

    b = 4
    x_batch = torch.randn(b * n, 1)
    out_batch = append_position_channels(
        x_state=x_batch,
        pos_nodes=pos,
        input_cfg=cfg,
        batch_size=b,
    )
    assert out_batch.shape == (b * n, 3)
    for bi in range(b):
        sl = slice(bi * n, (bi + 1) * n)
        assert torch.allclose(out_batch[sl, 1:], pos)


def test_apply_state_minmax_minus1_1_on_first_channel_only() -> None:
    x = torch.tensor(
        [
            [0.0, 10.0, 20.0],
            [0.5, 11.0, 21.0],
            [1.0, 12.0, 22.0],
        ],
        dtype=torch.float32,
    )
    cfg = InputFeatureConfig(
        include_pos=True,
        normalize_state_to_minus1_1=True,
        state_min=0.0,
        state_max=1.0,
        normalize_clip=False,
    )

    out = apply_state_minmax_minus1_1(x_model=x, input_cfg=cfg)
    assert torch.allclose(out[:, 0], torch.tensor([-1.0, 0.0, 1.0]))
    assert torch.allclose(out[:, 1:], x[:, 1:])
