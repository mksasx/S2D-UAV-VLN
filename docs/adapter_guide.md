# Benchmark adapter guide

An online adapter implements `s2d_uav.envs.base.NavigationEnv` and exports a factory:

```python
def make_env(config, seed, episode_id=None):
    return AerialVLNAdapter(config, split="val_unseen", seed=seed, episode_id=episode_id)
```

`reset()` and `step()` return `EnvObservation`/`EnvStep`. Required observation fields are RGB `[3,H,W]` in `[0,1]`, aligned metric depth `[1,H,W]`, local estimated pose `[x,y,z,yaw]`, resized-frame intrinsics, instruction, episode ID, and simulator-side distance. Proposal/frontier tensors must use `data.proposal_dim`; absent proposals/frontiers are zero-length tensors. Goal coordinates belong only inside the adapter/evaluator and must not be inserted into proposal, frontier, pose, or instruction features.

`distance_to_goal` must be the adapter's straight-line target distance in metres and must use one fixed coordinate convention throughout a reported run. The paper-aligned evaluator defines terminal NE from this value, SR as an explicit `STOP` at distance `<=20m`, and OSR as entering that inclusive radius at any step. Non-metric depth (for example AirVLN `DepthVis` in scenes 1/7) must be represented by `NaN`, never a normalized visualization value. `close()` should release sockets/processes; evaluation and GRPO call it even when an episode fails.

Use `action_mask` when only a subset of configured actions is reachable. `action_names` must exactly equal `data.actions`, including order. The framework validates this before rollout or evaluation.

For grouped GRPO, repeated resets with the same `episode_id` must reproduce the same instruction, start state, and hidden goal while different seeds affect policy/environment stochasticity only as intended by the benchmark. `EnvStep.info["stopped"]` must explicitly report stop behavior; `terminated` and `truncated` follow the simulator rules, but timeout/collision alone cannot satisfy the paper's SR definition.

Offline BC data should first be normalized with `s2d-uav normalize-data`. Preserve official episode/split IDs and retain evaluator-required metadata in the simulator's own trajectory log. The normalized manifest is a policy-training contract, not a replacement for the official evaluator.

Built-in and authoritative protocol details are documented in `docs/benchmark_protocols.md`. An external renderer may replace the rendering implementation, but changing action IDs, motion increments, the adapter distance convention, thresholds, STOP semantics, or horizons changes the protocol and must be reported as such.
