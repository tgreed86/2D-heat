from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from heat_data import build_periodic_grid_graph
from gnn_heat import (
    HeatSAGEModel,
    TARGET_MODE_DELTA,
    TARGET_MODE_RATE,
    TARGET_MODE_STATE,
    build_batched_edge_index,
    make_target,
    predict_type_from_target_mode,
)


def test_batched_edge_index_shape_and_offsets() -> None:
    nx = 5
    ny = 4
    n = nx * ny
    b = 3
    edge_index, _ = build_periodic_grid_graph(nx, ny)
    ei_b = build_batched_edge_index(edge_index, num_nodes=n, batch_size=b)

    assert ei_b.shape == (2, edge_index.shape[1] * b)

    e = edge_index.shape[1]
    assert torch.equal(ei_b[:, :e], edge_index)
    assert torch.equal(ei_b[:, e : 2 * e], edge_index + n)


def test_make_target_state_delta_and_rate() -> None:
    x = torch.tensor([[[1.0], [2.0]]], dtype=torch.float32)
    u_next = torch.tensor([[[1.5], [1.0]]], dtype=torch.float32)
    dt = 0.25

    y_state = make_target(x, u_next, dt=dt, target_mode=TARGET_MODE_STATE)
    y_delta = make_target(x, u_next, dt=dt, target_mode=TARGET_MODE_DELTA)
    y_rate = make_target(x, u_next, dt=dt, target_mode=TARGET_MODE_RATE)

    assert torch.allclose(y_state, u_next)
    assert torch.allclose(y_delta, (u_next - x))
    assert torch.allclose(y_rate, (u_next - x) / dt)


def test_sage_model_forward_shapes() -> None:
    nx = 6
    ny = 7
    n = nx * ny
    edge_index, _ = build_periodic_grid_graph(nx, ny)
    x = torch.randn(n, 1)

    model = HeatSAGEModel(hidden=64, layers=2, predict_type="state")
    y = model(x, edge_index)
    assert y.shape == (n, 1)

    model_rate = HeatSAGEModel(hidden=64, layers=2, predict_type="rate")
    y_rate = model_rate(x, edge_index)
    assert y_rate.shape == (n, 1)

    y_state_from_rate = model_rate.predict_state(x, edge_index, dt=0.1)
    assert y_state_from_rate.shape == (n, 1)

    # Multi-channel input (state + x,y positions) should still produce
    # single-channel state outputs.
    x_aug = torch.randn(n, 3)
    model_aug = HeatSAGEModel(
        in_channels=3,
        hidden=64,
        layers=2,
        predict_type="delta",
    )
    y_aug = model_aug(x_aug, edge_index)
    assert y_aug.shape == (n, 1)
    y_state_aug = model_aug.predict_state(x_aug, edge_index, dt=0.1)
    assert y_state_aug.shape == (n, 1)


def test_predict_type_from_target_mode_mapping() -> None:
    assert predict_type_from_target_mode("state") == "state"
    assert predict_type_from_target_mode("delta") == "delta"
    assert predict_type_from_target_mode("rate") == "rate"
