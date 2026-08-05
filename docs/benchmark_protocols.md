# Paper-aligned benchmark protocol adapters

One PyTorch policy is shared across benchmarks. Simulator mechanics remain isolated behind benchmark adapters because AerialVLN-S and OpenFly do not share an action space or horizon. Metric aggregation deliberately follows the common definition printed in the camera-ready paper, even where a benchmark's upstream evaluator uses a different STOP or boundary convention.

| Item | AerialVLN-S | OpenFly |
|---|---|---|
| authoritative code | [AirVLN/AirVLN](https://github.com/AirVLN/AirVLN), audited at `1c2fb6f17af3098d083edf31f13dec83dd65d1d3` | [OpenFly-Platform](https://github.com/SHAILAB-IPEC/OpenFly-Platform), audited at `c075075497a7122bad82f5b76b9be926ad5a81b3` |
| venue | [ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Liu_AerialVLN_Vision-and-Language_Navigation_for_UAVs_ICCV_2023_paper.html) | [arXiv](https://arxiv.org/abs/2502.18041), v7 states ICLR 2026 acceptance |
| actions | 8 official `AirsimActions` IDs | 10 IDs from `train/eval.py` |
| evaluation horizon | 500 actions | 100 actions |
| paper NE | adapter's terminal straight-line distance | adapter's terminal straight-line distance |
| paper SR | explicit `STOP` with terminal distance `<= 20m` | explicit `STOP` with terminal distance `<= 20m` |
| paper OSR | any visited distance `<= 20m` | any visited distance `<= 20m` |

The project validates benchmark action order and horizon plus the paper's 20 m radius at config load. To run a deliberately altered threshold, STOP rule, or horizon, set `evaluation.protocol: generic` and label the result as an ablation. `training.max_rollout_steps` remains the GRPO sampling horizon and never controls benchmark evaluation. Adapter-returned native metrics, when available, are retained only as audit data; the headline `ne/sr/osr` fields are always recomputed by `metrics.py` from the paper contract.

The exact AerialVLN ID order is `STOP`, `MOVE_FORWARD` (5m), `TURN_LEFT` (15°), `TURN_RIGHT` (15°), `GO_UP` (2m), `GO_DOWN` (2m), `MOVE_LEFT` (5m), `MOVE_RIGHT` (5m). The exact OpenFly evaluation ID order is `STOP`, forward 3m, turn left 30°, turn right 30°, up 3m, down 3m, lateral left 3m, lateral right 3m, forward 6m, forward 9m. Since OpenFly publishes integer IDs rather than stable symbolic names, `protocols.py` assigns explicit unit-bearing names in precisely this order.

## AerialVLN-S

Official resources:

- code and integrated evaluator: <https://github.com/AirVLN/AirVLN>
- official simulator package: <https://www.kaggle.com/datasets/shuboliu/aerialvln-simulators>
- AerialVLN-S annotations: <https://www.kaggle.com/datasets/shuboliu/aerialvln-s>

The simulator download is published under CC BY-NC 4.0. The audited GitHub repository has no root license file, so this project does not vendor its code or binaries. Follow the official README and use its Python 3.8 environment.

The official repository parses `sys.argv` during import, uses a top-level package called `src`, and pins an old AirSim stack. Importing it into this PyTorch environment is unsafe. The included localhost sidecar keeps those dependencies isolated:

```bash
# Terminal 1, official AirVLN Python environment
cd /opt/AirVLN
git checkout 1c2fb6f17af3098d083edf31f13dec83dd65d1d3
python -u airsim_plugin/AirVLNSimulatorServerTool.py --gpus 0

# Terminal 2, same official environment
python /Users/mazeyuan/course/论文/无人机视觉语言导航_副本2/scripts/aerialvln_sidecar.py \
  --official-root /opt/AirVLN --split val_unseen \
  --host 127.0.0.1 --port 39001 --authkey s2d-aerialvln --seed 42

# Terminal 3, this project's PyTorch environment
s2d-uav evaluate --config configs/aerialvln.yaml \
  --checkpoint /checkpoints/policy.pt --episodes 100 \
  --output runs/aerialvln/val_unseen.jsonl \
  model.oriented_rcnn_checkpoint=/checkpoints/oriented_rcnn_swin_tiny_xview.pth
```

The pickle-based transport is authenticated but intended only for a trusted localhost; do not bind it to a public interface. `configs/aerialvln.yaml` defaults to `val_unseen`. The upstream `scripts/eval.sh` shows `--EVAL_DATASET train`, which is a demonstration command, not the validation protocol.

AirVLN emits normalized depth. For most scenes the sidecar restores meters by multiplying by 100. Scenes 1 and 7 use `DepthVis`, which is not linearly metric; their depth is therefore converted to `NaN` by default so it cannot silently corrupt 3D back-projection. A calibrated metric replacement may be supplied through a custom adapter. The official README also asks users to verify raw RGB/BGR channel order; set `evaluation.simulator.rgb_order` after visual verification.

## OpenFly

Official resources:

- project page: <https://shailab-ipec.github.io/openfly/>
- reference platform/evaluator: <https://github.com/SHAILAB-IPEC/OpenFly-Platform>
- dataset: <https://huggingface.co/datasets/IPEC-COMMUNITY/OpenFly>
- scene assets: <https://huggingface.co/datasets/IPEC-COMMUNITY/OpenFly_DataGen>

The built-in adapter reads the pinned official `configs/eval_test.json` and uses the exact 10-action kinematics in `train/eval.py`. That manifest contains 240 episodes: 30 in each of six AirSim scenes and two UnrealCV/UE scenes. `configs/openfly.yaml` therefore uses `backend: openfly`, an empty `scene_filter`, and an exact scene/count guard. A missing or extra scene, a non-240 episode count, or an AirSim-only filter fails before evaluation instead of silently producing a subset result.

The renderer is selected per scene. AirSim uses metric `DepthPlanar`; UE uses the official UnrealCV camera interface and converts centimetre depth to metres for the policy geometry. Point `evaluation.simulator.root` at the pinned OpenFly checkout. With `launch: true`, the factory launches grouped scenes and sets the configured UnrealCV port before connecting. With `launch: false`, the matching scene must already be running at the configured host and port.

```bash
git -C /opt/OpenFly-Platform checkout c075075497a7122bad82f5b76b9be926ad5a81b3
s2d-uav evaluate --config configs/openfly.yaml \
  --checkpoint /checkpoints/policy.pt --episodes 240 \
  --output runs/openfly/test.jsonl \
  evaluation.simulator.root=/opt/OpenFly-Platform \
  evaluation.simulator.launch=true \
  model.oriented_rcnn_checkpoint=/checkpoints/oriented_rcnn_swin_tiny_xview.pth
```

The pinned test manifest requires only the AirSim and UE branches, so those are the two renderer families auto-routed by the built-in full-test backend. The wider OpenFly release also contains 3DGS/GTA assets, but they are not silently added to this specific test protocol. `backend: openfly_airsim` and a non-empty `scene_filter` remain available only for explicitly labeled subset/debug runs with `require_complete_test_set: false`. The upstream evaluator's native `<20m`/no-STOP behavior is not used for headline SR/OSR because the camera-ready paper defines `<=20m` and explicit stopping.

## Audit output

Every `evaluate --output ...` run writes:

- the full per-episode action/distance trace;
- protocol, scene, end reason, paper-aligned metrics, and adapter-returned audit metrics;
- aggregate NE/SR/OSR;
- the official horizon/radius;
- SHA-256 of the config source, fully resolved config (including CLI overrides), policy checkpoint, and Oriented R-CNN config/checkpoint.

These records establish which implementation was run. They cannot replace absent scene packages, locally trained detector weights, or policy checkpoints and do not imply reproduction of a published number by themselves.
