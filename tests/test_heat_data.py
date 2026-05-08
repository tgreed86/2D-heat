from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from heat_data import (
    TARGET_TYPE_NEXT,
    TARGET_TYPE_RATE,
    PeriodicHeatDataset,
    build_periodic_grid_graph,
    compute_dx_dy_dt,
    exact_heat_spectral_step,
    load_heat_dataset,
    save_heat_dataset,
)


def _node_id(ix: int, iy: int, ny: int) -> int:
    return ix * ny + iy


def test_periodic_grid_graph_connectivity() -> None:
    nx = 7
    ny = 5
    n = nx * ny
    edge_index, edge_attr = build_periodic_grid_graph(nx, ny, dx=0.1, dy=0.2)

    assert edge_index.shape == (2, 4 * n)
    assert edge_attr.shape[0] == 4 * n

    sources = edge_index[0]
    out_counts = torch.bincount(sources, minlength=n)
    assert torch.all(out_counts == 4)

    id00 = _node_id(0, 0, ny)
    targets_from_00 = set(edge_index[1][sources == id00].tolist())
    expected = {
        _node_id(1, 0, ny),
        _node_id(nx - 1, 0, ny),
        _node_id(0, 1, ny),
        _node_id(0, ny - 1, ny),
    }
    assert targets_from_00 == expected


def test_spectral_step_matches_analytic_mode_decay() -> None:
    nx = 32
    ny = 40
    Lx = 1.0
    Ly = 1.5
    nu = 0.02
    CFL = 0.2
    mx = 3
    my = 4

    dx, dy, dt = compute_dx_dy_dt(nx=nx, ny=ny, Lx=Lx, Ly=Ly, nu=nu, CFL=CFL)
    x = np.arange(nx, dtype=np.float64) * dx
    y = np.arange(ny, dtype=np.float64) * dy
    xx, yy = np.meshgrid(x, y, indexing="ij")

    u = np.sin(2.0 * np.pi * mx * xx / Lx) * np.cos(2.0 * np.pi * my * yy / Ly)
    u_next = exact_heat_spectral_step(u, nu=nu, dt=dt, Lx=Lx, Ly=Ly)

    lam = (2.0 * np.pi * mx / Lx) ** 2 + (2.0 * np.pi * my / Ly) ** 2
    analytic = np.exp(-nu * lam * dt) * u

    assert np.max(np.abs(u_next - analytic)) < 1e-12


def test_energy_monotone_decay_for_heat_equation() -> None:
    nx = 48
    ny = 48
    Lx = 1.0
    Ly = 1.0
    nu = 0.01
    CFL = 0.2

    dx, dy, dt = compute_dx_dy_dt(nx=nx, ny=ny, Lx=Lx, Ly=Ly, nu=nu, CFL=CFL)
    x = np.arange(nx, dtype=np.float64) * dx
    y = np.arange(ny, dtype=np.float64) * dy
    xx, yy = np.meshgrid(x, y, indexing="ij")
    u = (
        np.sin(2.0 * np.pi * 2 * xx / Lx) * np.sin(2.0 * np.pi * 3 * yy / Ly)
        + 0.3 * np.cos(2.0 * np.pi * 5 * xx / Lx) * np.cos(2.0 * np.pi * 4 * yy / Ly)
    )

    rms0 = np.sqrt(np.mean(u**2))
    u1 = exact_heat_spectral_step(u, nu=nu, dt=dt, Lx=Lx, Ly=Ly)
    rms1 = np.sqrt(np.mean(u1**2))
    assert rms1 <= rms0 + 1e-14


def test_reproducibility_with_seed() -> None:
    kwargs = dict(
        nx=16,
        ny=20,
        Lx=1.0,
        Ly=1.0,
        nu=0.01,
        CFL=0.2,
        num_samples=8,
        m_max_x=5,
        m_max_y=6,
        amplitude=1.0,
        spectral_decay=1.0,
        target_type=TARGET_TYPE_RATE,
    )

    dset_a = PeriodicHeatDataset(seed=1234, **kwargs)
    dset_b = PeriodicHeatDataset(seed=1234, **kwargs)
    dset_c = PeriodicHeatDataset(seed=4321, **kwargs)

    assert torch.allclose(dset_a.x, dset_b.x)
    assert torch.allclose(dset_a.y, dset_b.y)
    assert torch.allclose(dset_a.u_next, dset_b.u_next)

    assert not torch.allclose(dset_a.x, dset_c.x)


def test_target_type_output_definition() -> None:
    kwargs = dict(
        nx=12,
        ny=10,
        Lx=1.0,
        Ly=1.0,
        nu=0.01,
        CFL=0.2,
        num_samples=6,
        m_max_x=4,
        m_max_y=4,
        amplitude=1.0,
        spectral_decay=1.0,
        seed=2026,
    )
    dset_next = PeriodicHeatDataset(target_type=TARGET_TYPE_NEXT, **kwargs)
    dset_rate = PeriodicHeatDataset(target_type=TARGET_TYPE_RATE, **kwargs)

    assert torch.allclose(dset_next.y, dset_next.u_next)

    dt = float(dset_rate.metadata["dt"])
    expected_rate = (dset_rate.u_next - dset_rate.x) / dt
    assert torch.allclose(dset_rate.y, expected_rate, rtol=1e-4, atol=1e-4)


def test_nonpositive_nu_raises() -> None:
    with pytest.raises(ValueError, match="nu"):
        PeriodicHeatDataset(nu=0.0)


def test_rollout_window_pair_count_and_indices() -> None:
    dset = PeriodicHeatDataset(
        nx=8,
        ny=9,
        Lx=1.0,
        Ly=1.0,
        nu=0.01,
        CFL=0.2,
        num_samples=3,
        window=5,
        m_max_x=4,
        m_max_y=4,
        amplitude=1.0,
        spectral_decay=1.0,
        target_type=TARGET_TYPE_NEXT,
        seed=7,
    )

    assert len(dset) == 15
    assert int(dset.metadata["num_samples"]) == 3
    assert int(dset.metadata["window"]) == 5
    assert int(dset.metadata["num_pairs"]) == 15

    assert dset.pair_trajectory_id is not None
    assert dset.pair_time_index is not None
    assert dset.rollout_states is not None
    assert tuple(dset.rollout_states.shape) == (3, 6, 8 * 9, 1)

    traj = dset.pair_trajectory_id.cpu().numpy()
    tidx = dset.pair_time_index.cpu().numpy()
    assert np.array_equal(np.unique(traj), np.array([0, 1, 2]))
    for s in range(3):
        assert np.sum(traj == s) == 5
    for s in range(3):
        tvals = tidx[traj == s]
        assert np.array_equal(np.sort(tvals), np.arange(5))


def test_rollout_states_match_flattened_pairs() -> None:
    dset = PeriodicHeatDataset(
        nx=10,
        ny=8,
        Lx=1.0,
        Ly=1.0,
        nu=0.01,
        CFL=0.2,
        num_samples=2,
        window=4,
        m_max_x=4,
        m_max_y=4,
        amplitude=1.0,
        spectral_decay=1.0,
        target_type=TARGET_TYPE_NEXT,
        seed=42,
    )
    assert dset.rollout_states is not None
    assert dset.pair_trajectory_id is not None
    assert dset.pair_time_index is not None

    k = 5
    sid = int(dset.pair_trajectory_id[k].item())
    t = int(dset.pair_time_index[k].item())
    x_ref = dset.rollout_states[sid, t]
    u_next_ref = dset.rollout_states[sid, t + 1]

    assert torch.allclose(dset.x[k], x_ref)
    assert torch.allclose(dset.u_next[k], u_next_ref)


def test_save_load_preserves_rollout_metadata_and_ids(tmp_path: Path) -> None:
    dset = PeriodicHeatDataset(
        nx=8,
        ny=10,
        Lx=1.0,
        Ly=1.0,
        nu=0.01,
        CFL=0.2,
        num_samples=4,
        window=3,
        m_max_x=4,
        m_max_y=4,
        amplitude=1.0,
        spectral_decay=1.0,
        target_type=TARGET_TYPE_RATE,
        seed=1,
    )
    out = tmp_path / "rollout_data.npz"
    save_heat_dataset(dset, out)
    loaded = load_heat_dataset(out)

    assert int(loaded.metadata["window"]) == 3
    assert int(loaded.metadata["num_samples"]) == 4
    assert int(loaded.metadata["num_pairs"]) == 12
    assert loaded.pair_trajectory_id is not None
    assert loaded.pair_time_index is not None
    assert loaded.rollout_states is not None
    assert tuple(loaded.rollout_states.shape) == (4, 4, 8 * 10, 1)
