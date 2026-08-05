# Rebuttal experiment matrix

All commands below target AerialVLN-S validation-unseen. They intentionally write new trajectory logs; table values must be produced by the pinned official-protocol simulator/evaluator path, never copied from the paper.

```bash
# Full model
s2d-uav evaluate --config configs/aerialvln.yaml --checkpoint "$CKPT" \
  --output runs/full/seed42.jsonl

# Component/history isolation
s2d-uav evaluate --config configs/aerialvln.yaml --checkpoint "$NO_DTA_CKPT" \
  --output runs/no_dta/seed42.jsonl \
  model.history_aggregation=none model.use_sparse_grounding=false
s2d-uav evaluate --config configs/aerialvln.yaml --checkpoint "$NO_LOC_CKPT" \
  --output runs/no_loc/seed42.jsonl \
  model.use_loc=false
s2d-uav evaluate --config configs/aerialvln.yaml --checkpoint "$MEAN_HISTORY_CKPT" \
  --output runs/mean_history/seed42.jsonl \
  model.history_aggregation=mean model.use_sparse_grounding=false

# Camera-ready Gaussian protocol: independent RGB-channel noise in [0,1], clipping,
# no depth perturbation. Use the same checkpoint/evaluator and record each noise seed.
s2d-uav evaluate --config configs/aerialvln.yaml --checkpoint "$CKPT" \
  --rgb-noise-sigma 0.10 \
  --noise-seed 42 --output runs/noise010/seed42.jsonl

# Three-seed sample mean ± standard deviation.
s2d-uav aggregate-seeds --inputs runs/full/seed7.metrics.json \
  runs/full/seed42.metrics.json runs/full/seed2025.metrics.json \
  --output runs/full/three_seed.json
```

Reward variants are trained by setting unwanted weights to zero. The exact `Basic GRPO` definition was not supplied in the paper workspace, so no command assigns it a guessed reward. The fully specified variants are:

```bash
# Semantic-only
reward.progress_weight=0 reward.goal_weight=0 reward.revisit_weight=0 reward.deviation_weight=0
# Full without semantic (requested follow-up)
reward.semantic_weight=0
# Progress-only
reward.semantic_weight=0 reward.goal_weight=0 reward.revisit_weight=0 reward.deviation_weight=0
# Goal/stop-only
reward.progress_weight=0 reward.semantic_weight=0 reward.revisit_weight=0 reward.deviation_weight=0
# Path-compliance-only
reward.progress_weight=0 reward.semantic_weight=0 reward.goal_weight=0
```

Each reward variant requires a separately trained GRPO checkpoint. Evaluation-only weight overrides do not change a trained policy and therefore do not constitute an ablation.
