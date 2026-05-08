# 2D Heat Equation Toy GNN

This project mirrors the `1D_advection/` workflow but for the periodic 2D heat equation:

\[
\partial_t u = \nu (u_{xx} + u_{yy})
\]

The goal is to train a **vanilla GraphSAGE model** (no physics operator inputs) on exact spectral labels and evaluate one-step and rollout behavior.

## Workflow

1. Generate dataset:

```bash
python scripts/generate_heat_data.py \
  --nx 32 --ny 32 \
  --num-samples 100 \
  --window 100 \
  --m-max-x 8 --m-max-y 8 \
  --nu 0.01 --CFL 0.2 \
  --target-type rate \
  --out data/rollout/100_samples/heat_train.npz
```

2. Plot dataset preview:

```bash
python scripts/plot_heat_data.py \
  --dataset data/rollout/100_samples/heat_train.npz \
  --num-plot 4 \
  --out data/rollout/100_samples/heat_train_preview.png
```

3. Train model:

```bash
python scripts/train_gnn_heat.py --config config_gnn_heat.json
```

4. Rollout evaluation:

```bash
python scripts/rollout_gnn_heat.py \
  --checkpoint runs/vanilla_gnn/heat/multiple_sample_rollout_training_5ts/500ep_include_pos_lr-1e-3/checkpoint_best.pt
```

5. Plot training curves:

```bash
python scripts/plot_training_history.py \
  --run-dir runs/vanilla_gnn/heat/multiple_sample_rollout_training_5ts/500ep_include_pos_lr-1e-3 \
  --no-show
```

Optional extra diagnostics:

```bash
python scripts/analyze_rollout_diagnostics.py \
  --rollout-npz runs/vanilla_gnn/heat/multiple_sample_rollout_training_5ts/500ep_include_pos_lr-1e-3/rollout_eval.npz \
  --dt 0.01
```
