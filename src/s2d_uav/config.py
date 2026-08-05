from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar, get_type_hints

import yaml

T = TypeVar("T")


@dataclass(slots=True)
class DataConfig:
    root: str = "."
    train_manifest: str = "data/train.jsonl"
    val_manifest: str = "data/val.jsonl"
    image_size: tuple[int, int] = (224, 224)
    depth_scale: float = 1.0
    max_instruction_tokens: int = 256
    max_proposals: int = 20
    proposal_dim: int = 256
    num_workers: int = 4
    actions: list[str] = field(
        default_factory=lambda: ["FORWARD", "BACKWARD", "LEFT", "RIGHT", "UP", "DOWN", "STOP"]
    )


@dataclass(slots=True)
class ModelConfig:
    hidden_dim: int = 768
    text_vocab_size: int = 32768
    text_layers: int = 4
    text_heads: int = 12
    vision_channels: tuple[int, ...] = (64, 128, 256)
    sensor_range: float = 200.0
    graph_layers: int = 2
    graph_merge_radius: float = 4.0
    graph_edge_radius: float = 12.0
    history_size: int = 14
    keyframes: int = 2
    loc_window: int = 4
    loc_epsilon: float = 1e-6
    use_semantic_spatial: bool = True
    landmark_backend: Literal["cached", "oriented_rcnn"] = "cached"
    oriented_rcnn_config: str = ""
    oriented_rcnn_checkpoint: str = ""
    oriented_rcnn_score_threshold: float = 0.35
    oriented_rcnn_device: str = "auto"
    oriented_rcnn_bgr_input: bool = True
    history_aggregation: Literal["dta", "mean", "none"] = "dta"
    use_sparse_grounding: bool = True
    sparse_grounding_backend: Literal["cached", "grounding_dino"] = "cached"
    grounding_dino_name: str = "IDEA-Research/grounding-dino-base"
    grounding_box_threshold: float = 0.35
    grounding_text_threshold: float = 0.25
    use_loc: bool = True
    decoder_backend: Literal["lightweight", "qwen2_5_vl"] = "lightweight"
    decoder_name: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    decoder_layers: int = 4
    decoder_heads: int = 12
    decoder_dropout: float = 0.1
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    freeze_vision: bool = False
    freeze_text: bool = False


@dataclass(slots=True)
class PromptConfig:
    # Empty uses the templates packaged in s2d_uav.assets. Set a directory to
    # reproduce or test an explicitly versioned external prompt bundle.
    directory: str = ""
    navigation_max_tokens: int = 128


@dataclass(slots=True)
class RewardConfig:
    gamma: float = 0.99
    progress_weight: float = 1.0
    semantic_weight: float = 0.35
    revisit_weight: float = 0.15
    deviation_weight: float = 0.25
    goal_weight: float = 2.0
    success_radius: float = 20.0
    deviation_margin: float = 1.0
    revisit_window: int = 8
    revisit_decay: float = 0.5
    revisit_radius: float = 4.0
    revisit_height: float = 0.5
    revisit_visual_threshold: float = 0.6
    normalization_epsilon: float = 1e-6


@dataclass(slots=True)
class TrainingConfig:
    bc_epochs: int = 10
    grpo_epochs: int = 3
    batch_size: int = 32
    grpo_group_size: int = 8
    max_rollout_steps: int = 64
    fusion_lr: float = 1e-4
    lora_lr: float = 2e-5
    grpo_lr: float = 5e-6
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    clip_ratio: float = 0.2
    kl_beta: float = 0.02
    advantage_epsilon: float = 1e-6
    updates_per_rollout: int = 1


@dataclass(slots=True)
class SimulatorConfig:
    backend: Literal[
        "toy", "external", "aerialvln_sidecar", "openfly", "openfly_airsim"
    ] = "toy"
    host: str = "127.0.0.1"
    port: int = 39001
    authkey: str = "s2d-aerialvln"
    root: str = ""
    launch: bool = False
    rgb_order: Literal["rgb", "bgr"] = "rgb"
    camera_hfov_deg: float = 90.0
    connect_timeout: float = 30.0
    scene_startup_seconds: float = 10.0
    scene_filter: str = ""
    require_complete_test_set: bool = False
    required_scenes: list[str] = field(default_factory=list)
    expected_episode_count: int = 0
    expected_episodes_per_scene: int = 0


@dataclass(slots=True)
class EvaluationConfig:
    protocol: Literal["generic", "aerialvln", "openfly"] = "generic"
    max_steps: int = 64
    success_radius: float = 20.0
    split: str = "val_unseen"
    manifest: str = ""
    simulator: SimulatorConfig = field(default_factory=SimulatorConfig)


@dataclass(slots=True)
class RuntimeConfig:
    device: str = "auto"
    precision: Literal["fp32", "fp16", "bf16"] = "bf16"
    output_dir: str = "runs/default"
    log_every: int = 20
    save_every: int = 1
    deterministic: bool = True


@dataclass(slots=True)
class ProjectConfig:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    prompts: PromptConfig = field(default_factory=PromptConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def validate(self) -> None:
        if not self.data.actions or len(set(self.data.actions)) != len(self.data.actions):
            raise ValueError("data.actions must be a non-empty list of unique action names")
        if "STOP" not in self.data.actions:
            raise ValueError("data.actions must contain STOP")
        if self.model.hidden_dim % self.model.text_heads:
            raise ValueError("model.hidden_dim must be divisible by model.text_heads")
        if self.model.hidden_dim % self.model.decoder_heads:
            raise ValueError("model.hidden_dim must be divisible by model.decoder_heads")
        if self.model.history_size < 1 or self.model.keyframes < 0:
            raise ValueError("history_size must be positive and keyframes non-negative")
        if self.model.keyframes > self.model.history_size:
            raise ValueError("keyframes cannot exceed history_size")
        if self.prompts.navigation_max_tokens < 1:
            raise ValueError("prompts.navigation_max_tokens must be positive")
        from .prompts import PromptCatalog
        from .tokenizer import TOKEN_PATTERN

        prompt_catalog = PromptCatalog.load(self.prompts.directory or None)
        navigation_contract = prompt_catalog.navigation_contract(
            self.evaluation.protocol, self.data.actions
        )
        required_prompt_tokens = len(TOKEN_PATTERN.findall(navigation_contract)) + 2
        if self.prompts.navigation_max_tokens < required_prompt_tokens:
            raise ValueError(
                "prompts.navigation_max_tokens would truncate the navigation/action contract: "
                f"requires at least {required_prompt_tokens}, got "
                f"{self.prompts.navigation_max_tokens}"
            )
        if self.model.history_aggregation not in {"dta", "mean", "none"}:
            raise ValueError("model.history_aggregation must be dta, mean, or none")
        if self.model.landmark_backend not in {"cached", "oriented_rcnn"}:
            raise ValueError("model.landmark_backend must be cached or oriented_rcnn")
        if self.model.landmark_backend == "oriented_rcnn" and not (
            self.model.oriented_rcnn_config and self.model.oriented_rcnn_checkpoint
        ):
            raise ValueError(
                "model.oriented_rcnn_config and model.oriented_rcnn_checkpoint are required "
                "when landmark_backend=oriented_rcnn"
            )
        if not 0 <= self.model.oriented_rcnn_score_threshold <= 1:
            raise ValueError("model.oriented_rcnn_score_threshold must be in [0, 1]")
        if self.model.sparse_grounding_backend not in {"cached", "grounding_dino"}:
            raise ValueError("model.sparse_grounding_backend must be cached or grounding_dino")
        for name in ("grounding_box_threshold", "grounding_text_threshold"):
            if not 0 <= getattr(self.model, name) <= 1:
                raise ValueError(f"model.{name} must be in [0, 1]")
        if min(self.data.image_size) <= 0:
            raise ValueError("image_size values must be positive")
        if self.reward.revisit_window < 1:
            raise ValueError("reward.revisit_window must be positive")
        if self.training.grpo_group_size < 2:
            raise ValueError("GRPO requires a group size of at least two")
        if self.evaluation.max_steps < 1:
            raise ValueError("evaluation.max_steps must be positive")
        if self.evaluation.success_radius <= 0:
            raise ValueError("evaluation.success_radius must be positive")
        if not 1 <= self.evaluation.simulator.port <= 65535:
            raise ValueError("evaluation.simulator.port must be a valid TCP port")
        if not 0 < self.evaluation.simulator.camera_hfov_deg < 180:
            raise ValueError("evaluation.simulator.camera_hfov_deg must be in (0, 180)")
        simulator = self.evaluation.simulator
        if simulator.backend in {"openfly", "openfly_airsim"} and not self.evaluation.manifest:
            raise ValueError("evaluation.manifest is required for an OpenFly backend")
        if simulator.require_complete_test_set:
            if simulator.backend != "openfly":
                raise ValueError(
                    "require_complete_test_set requires simulator.backend=openfly so all "
                    "renderer families can be routed"
                )
            if simulator.scene_filter:
                raise ValueError(
                    "scene_filter must be empty when require_complete_test_set=true"
                )
            if not simulator.required_scenes:
                raise ValueError(
                    "required_scenes must enumerate the pinned OpenFly test scenes when "
                    "require_complete_test_set=true"
                )
            if len(set(simulator.required_scenes)) != len(simulator.required_scenes):
                raise ValueError("required_scenes must not contain duplicates")
            if simulator.expected_episode_count < 1:
                raise ValueError(
                    "expected_episode_count must be positive when "
                    "require_complete_test_set=true"
                )
            if simulator.expected_episodes_per_scene < 1:
                raise ValueError(
                    "expected_episodes_per_scene must be positive when "
                    "require_complete_test_set=true"
                )
            if (
                len(simulator.required_scenes) * simulator.expected_episodes_per_scene
                != simulator.expected_episode_count
            ):
                raise ValueError(
                    "required_scenes, expected_episodes_per_scene, and "
                    "expected_episode_count are inconsistent"
                )
        for name in ("warmup_ratio", "clip_ratio"):
            value = getattr(self.training, name)
            if not 0 <= value <= 1:
                raise ValueError(f"training.{name} must be in [0, 1]")
        from .protocols import validate_official_protocol

        validate_official_protocol(
            self.evaluation.protocol,
            self.data.actions,
            self.evaluation.max_steps,
            self.evaluation.success_radius,
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _construct(cls: type[T], values: dict[str, Any]) -> T:
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for item in dataclasses.fields(cls):
        if item.name not in values:
            continue
        value = values[item.name]
        hinted = hints.get(item.name)
        if dataclasses.is_dataclass(hinted) and isinstance(value, dict):
            value = _construct(hinted, value)
        elif isinstance(getattr(cls(), item.name), tuple) and isinstance(value, list):
            value = tuple(value)
        kwargs[item.name] = value
    unknown = set(values) - {item.name for item in dataclasses.fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**kwargs)


def _parse_override(value: str) -> Any:
    return yaml.safe_load(value)


def _apply_override(document: dict[str, Any], expression: str) -> None:
    if "=" not in expression:
        raise ValueError(f"Override must have key=value form: {expression!r}")
    dotted_key, raw_value = expression.split("=", 1)
    keys = dotted_key.split(".")
    cursor = document
    for key in keys[:-1]:
        child = cursor.setdefault(key, {})
        if not isinstance(child, dict):
            raise ValueError(f"Cannot descend through non-mapping override key {key!r}")
        cursor = child
    cursor[keys[-1]] = _parse_override(raw_value)


def load_config(path: str | Path, overrides: list[str] | None = None) -> ProjectConfig:
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        document = yaml.safe_load(handle) or {}
    if not isinstance(document, dict):
        raise ValueError(f"Config root must be a mapping: {source}")
    for override in overrides or []:
        _apply_override(document, override)
    config = _construct(ProjectConfig, document)
    config.validate()
    return config
