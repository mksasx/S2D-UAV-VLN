# Paper–code alignment record

This record treats the camera-ready equations as the implementation source of truth. It also makes the formerly unresolved choices explicit so a checkpoint can be audited without reverse engineering.

| Paper item | Implementation | File |
|---|---|---|
| Eq. (1), policy-visible state | `StepBatch` exposes RGB-D, episode-local pose, history, topology, and instruction. Goal coordinates never enter the policy type. | `types.py`, `envs/base.py` |
| Eq. (4), spatial cue | Median positive finite in-box depth, calibrated back-projection, camera-to-body transform, normalized bearing/range/vertical offset/area scale; invalid depth uses a learned embedding. | `models/geometry.py`, `models/encoders.py` |
| Eqs. (5–8), grounding/topology | Scaled instruction/object relevance, zero residual for no proposals, GCN topology encoding, and multi-head observation-to-graph attention. | `models/encoders.py`, `models/topology.py` |
| Eqs. (9–12), DTA | All retained states receive differentiable weights. Hard Top-K indices are selected from `weights.detach()`; therefore sparse routing is stop-gradient. | `models/temporal.py` |
| Eqs. (13–15), structured memory | Selected cached landmark tuples are serialized with category, `xyxy` image region, and 5D spatial cue. `LMEnc` is the shared trainable/frozen text encoder according to `freeze_text`; its token sequence becomes auxiliary memory. | `models/temporal.py`, `prompts/structured_history.txt`, `prompts/history_frame.txt`, `prompts/landmark.txt` |
| Eqs. (16–17), LOC | Activation requires a full stagnation window and no newly explored node. Cosine is mapped to `[0,1]`; frontier graph distances use per-frontier min–max normalization; a single frontier receives distance 0; empty/unreachable sets return a zero cue. | `models/loc.py`, `models/topology.py` |
| Eqs. (18–24), reward | Distance normalization/clipping, next-view semantic reward, finite revisit window, pose/altitude/descriptor gates, and clipped deviation count are implemented literally. | `rewards.py` |
| Eq. (25), `Fuse_dec` | Token concatenation with learned `[NAV]`, `[OBS]`, `[HIS]`, `[RAG]`, and `[LOC]` markers plus segment embeddings and LayerNorm. `[NAV]` contains the released policy/action contract followed by raw instruction tokens. Prompt/LOC segments are masked when absent. | `models/decoder.py`, `models/policy.py`, `prompts/navigation_system.txt`, `prompts/action_contract.txt` |
| Eqs. (26–28), GRPO | Population standard deviation (`unbiased=False`), per-trajectory length normalization, clipped importance ratio using stored old action log-probability, exact categorical KL to a frozen BC decoder on the same fused context. | `losses.py`, `rollout.py`, `trainers.py` |
| Eqs. (29–30), two stages | Masked action cross-entropy for BC; negative GRPO objective for stage 2. | `losses.py`, `trainers.py` |
| Benchmark metrics | AerialVLN and OpenFly keep their benchmark action orders and horizons, while both named protocols implement the paper's common NE/SR/OSR contract: adapter terminal straight-line NE, explicit STOP within the inclusive 20 m radius for SR, and entering that radius at any step for OSR. Evaluation never reuses the GRPO rollout horizon. | `protocols.py`, `evaluation.py`, `envs/aerialvln.py`, `envs/openfly.py` |

## Benchmark semantics

- `distance_to_goal` is produced by the benchmark adapter as a straight-line distance in metres; its coordinate convention must stay fixed within each reported run.
- A wrong `STOP` receives no goal bonus. For both paper protocols, SR requires an explicit `STOP` at distance `<=20m`; timeout or collision inside the radius does not count as success.
- OSR is independent of the terminal action and becomes one as soon as any recorded distance is `<=20m`.
- The policy consumes only the adapter's episode-local estimated pose. An adapter must not populate it with hidden simulator truth if that truth is not sensor-visible.
- Reachable actions can be supplied as an action mask. The exact integer action order is configuration, never inferred from a dataset name.

## External component boundary

`LandmarkProvider` is the current-view object-perception interface; `SparseGroundingProvider` is a separate frozen instruction-conditioned interface called only after DTA hard Top-K routing. The included Hugging Face Grounding-DINO adapter operates only on selected historical RGB frames and recomputes the aligned-depth spatial cue. The paper PDF identifies O-RCNN as Oriented R-CNN and gives Swin-Tiny+xView, AdamW, 12 epochs, batch size 8, and LR `2e-4`. The code follows that setup through official MMRotate but does not claim a nonexistent public FELA xView checkpoint. The Qwen2.5-VL and frozen CLIP backends use their official Hugging Face classes and are optional dependencies. Because no identified pretrained base-RGB/text state encoder was supplied, the compact encoders in the paper-scale configs are trainable; they must be replaced or frozen only when the corresponding original checkpoint is known.

## Ablation semantics

- `history_aggregation=dta`: instruction-weighted full history.
- `history_aggregation=mean`: uniform full-history pooling.
- `history_aggregation=none`: zero history context and no sparse selection.
- `use_sparse_grounding=false`: preserves the full-history state but removes auxiliary Top-K prompt memory.
- `use_loc=false`: forces a zero LOC cue.
- `use_semantic_spatial=false`: retains the base RGB token and removes the object residual.

Each structural variant needs its own trained checkpoint. Runtime flags are safeguards and evaluation routing; they do not retroactively create a valid training ablation.
