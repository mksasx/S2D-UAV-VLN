from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.nn import functional as F

from .config import RewardConfig
from .types import RewardBreakdown, RewardSignals


class CompositeReward:
    def __init__(self, config: RewardConfig) -> None:
        self.config = config
        self.deviation_count = 0

    def reset(self) -> None:
        self.deviation_count = 0

    def __call__(self, signals: RewardSignals) -> RewardBreakdown:
        config = self.config
        denominator = max(signals.initial_distance, config.normalization_epsilon)
        previous = min(max(signals.previous_distance / denominator, 0.0), 1.0)
        next_distance = min(max(signals.next_distance / denominator, 0.0), 1.0)
        progress = config.progress_weight * (previous - next_distance)
        stopped = signals.action == signals.stop_action
        goal = (
            config.goal_weight
            if stopped and signals.next_distance <= config.success_radius
            else 0.0
        )
        semantic_similarity = F.cosine_similarity(
            signals.next_image_embedding.flatten()[None],
            signals.instruction_embedding.flatten()[None],
        ).item()
        semantic = config.semantic_weight * semantic_similarity

        revisit = 0.0
        history = list(zip(signals.previous_poses, signals.previous_image_embeddings, strict=True))
        history = history[-config.revisit_window :]
        for reverse_offset, (pose, image_embedding) in enumerate(reversed(history), 1):
            spatial_distance = torch.linalg.vector_norm(signals.next_pose[:3] - pose[:3]).item()
            height_distance = abs(float(signals.next_pose[2] - pose[2]))
            visual = (
                1
                + F.cosine_similarity(
                    signals.next_image_embedding.flatten()[None], image_embedding.flatten()[None]
                ).item()
            ) / 2
            if (
                spatial_distance <= config.revisit_radius
                and height_distance <= config.revisit_height
                and visual >= config.revisit_visual_threshold
            ):
                revisit -= config.revisit_weight * math.exp(-config.revisit_decay * reverse_offset)

        if signals.next_distance > signals.previous_distance + config.deviation_margin:
            self.deviation_count += 1
        else:
            self.deviation_count = 0
        normalized_count = min(self.deviation_count, config.revisit_window) / config.revisit_window
        deviation = -config.deviation_weight * normalized_count * next_distance
        path = revisit + deviation
        return RewardBreakdown(
            total=progress + goal + semantic + path,
            progress=progress,
            goal=goal,
            semantic=semantic,
            path=path,
            revisit=revisit,
            deviation=deviation,
        )


class RewardEncoder(nn.Module, ABC):
    @abstractmethod
    def encode_images(self, images: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def encode_texts(self, texts: list[str], device: torch.device) -> torch.Tensor: ...


class FrozenCLIPRewardEncoder(RewardEncoder):
    """Frozen CLIP encoder used by Eq. (21) and revisit verification."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32") -> None:
        super().__init__()
        try:
            from transformers import AutoProcessor, CLIPModel
        except ImportError as error:
            raise RuntimeError("CLIP rewards require `pip install -e '.[hf]'`") from error
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model.requires_grad_(False).eval()

    @torch.no_grad()
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        pixel_values = self.processor(images=images, return_tensors="pt")["pixel_values"]
        pixel_values = pixel_values.to(next(self.model.parameters()).device)
        return F.normalize(self.model.get_image_features(pixel_values=pixel_values), dim=-1)

    @torch.no_grad()
    def encode_texts(self, texts: list[str], device: torch.device) -> torch.Tensor:
        inputs = self.processor(text=texts, padding=True, return_tensors="pt")
        inputs = {
            key: value.to(next(self.model.parameters()).device) for key, value in inputs.items()
        }
        return F.normalize(self.model.get_text_features(**inputs), dim=-1).to(device)


class SharedSpaceRewardEncoder(RewardEncoder):
    """Small deterministic reward encoder for smoke tests; not a paper-result substitute."""

    def __init__(self, dimension: int = 64) -> None:
        super().__init__()
        self.dimension = dimension
        generator = torch.Generator().manual_seed(173)
        image_projection = torch.randn(3, dimension, generator=generator)
        self.register_buffer("image_projection", image_projection)

    @torch.no_grad()
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        colors = images.mean(dim=(-2, -1))
        return F.normalize(colors @ self.image_projection, dim=-1)

    @torch.no_grad()
    def encode_texts(self, texts: list[str], device: torch.device) -> torch.Tensor:
        # Color words share the exact basis used by synthetic RGB observations.
        color_map = {
            "red": torch.tensor([1.0, 0.0, 0.0], device=device),
            "green": torch.tensor([0.0, 1.0, 0.0], device=device),
            "blue": torch.tensor([0.0, 0.0, 1.0], device=device),
        }
        vectors = []
        for text in texts:
            color = next((value for key, value in color_map.items() if key in text.lower()), None)
            if color is None:
                color = torch.ones(3, device=device) / 3
            vectors.append(color @ self.image_projection.to(device))
        return F.normalize(torch.stack(vectors), dim=-1)
