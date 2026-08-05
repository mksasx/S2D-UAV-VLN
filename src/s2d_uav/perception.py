from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .config import ProjectConfig
from .data.io import deterministic_feature
from .types import StepBatch


@dataclass(slots=True)
class LandmarkBatch:
    boxes: torch.Tensor
    features: torch.Tensor
    mask: torch.Tensor
    labels: list[list[str]]


class LandmarkProvider(nn.Module, ABC):
    """Strict extension point for ORCNN, Grounding DINO, or cached detections."""

    @abstractmethod
    def forward(self, batch: StepBatch) -> LandmarkBatch: ...


class PrecomputedLandmarkProvider(LandmarkProvider):
    """Use descriptors stored in the normalized manifest or supplied by an environment."""

    def forward(self, batch: StepBatch) -> LandmarkBatch:
        return LandmarkBatch(
            boxes=batch.proposal_boxes,
            features=batch.proposal_features,
            mask=batch.proposal_mask,
            labels=batch.proposal_labels,
        )


def _oriented_boxes_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert hbox, rbox (cx,cy,w,h,angle), or qbox tensors to enclosing xyxy boxes."""
    if boxes.ndim != 2:
        raise ValueError(f"Detector boxes must be rank two, got {tuple(boxes.shape)}")
    if boxes.shape[1] == 4:
        return boxes
    if boxes.shape[1] == 5:
        center_x, center_y, width, height, angle = boxes.unbind(-1)
        cosine, sine = angle.cos().abs(), angle.sin().abs()
        half_width = (cosine * width + sine * height) / 2
        half_height = (sine * width + cosine * height) / 2
        return torch.stack(
            [
                center_x - half_width,
                center_y - half_height,
                center_x + half_width,
                center_y + half_height,
            ],
            dim=-1,
        )
    if boxes.shape[1] == 8:
        points = boxes.reshape(-1, 4, 2)
        minimum = points.amin(dim=1)
        maximum = points.amax(dim=1)
        return torch.cat([minimum, maximum], dim=-1)
    raise ValueError(f"Unsupported detector box width {boxes.shape[1]}; expected 4, 5, or 8")


def _model_class_names(model: Any) -> list[str]:
    metadata = getattr(model, "dataset_meta", None)
    if isinstance(metadata, dict) and metadata.get("classes"):
        return [str(item) for item in metadata["classes"]]
    classes = getattr(model, "CLASSES", None)
    return [str(item) for item in classes] if classes else []


def _modern_detections(result: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    instances = getattr(result, "pred_instances", None)
    if instances is None:
        return None
    raw_boxes = getattr(instances, "bboxes", None)
    if raw_boxes is None:
        return None
    boxes = getattr(raw_boxes, "tensor", raw_boxes)
    return (
        torch.as_tensor(boxes).detach().cpu().float(),
        torch.as_tensor(instances.scores).detach().cpu().float(),
        torch.as_tensor(instances.labels).detach().cpu().long(),
    )


def _legacy_detections(result: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if isinstance(result, tuple):
        result = result[0]
    if not isinstance(result, (list, tuple)):
        raise TypeError(f"Unsupported MMRotate inference result: {type(result).__name__}")
    boxes, scores, labels = [], [], []
    for class_id, class_result in enumerate(result):
        array = np.asarray(class_result)
        if array.size == 0:
            continue
        if array.ndim != 2 or array.shape[1] not in {5, 6, 9}:
            raise ValueError(
                "Legacy MMRotate result rows must be xyxy+score, rbox+score, or qbox+score"
            )
        boxes.append(torch.from_numpy(array[:, :-1]).float())
        scores.append(torch.from_numpy(array[:, -1]).float())
        labels.append(torch.full((array.shape[0],), class_id, dtype=torch.long))
    if not boxes:
        return torch.zeros(0, 5), torch.zeros(0), torch.zeros(0, dtype=torch.long)
    return torch.cat(boxes), torch.cat(scores), torch.cat(labels)


class OrientedRCNNLandmarkProvider(LandmarkProvider):
    """Frozen MMRotate Oriented R-CNN adapter with class-semantic proposal features.

    The detector is deliberately excluded from the policy state dict: its config/checkpoint
    are immutable external artifacts and are hashed in evaluation metadata.
    """

    def __init__(
        self,
        config_path: str,
        checkpoint_path: str,
        *,
        feature_dim: int,
        max_proposals: int,
        score_threshold: float = 0.35,
        device: str = "auto",
        bgr_input: bool = True,
    ) -> None:
        super().__init__()
        for value, label in ((config_path, "config"), (checkpoint_path, "checkpoint")):
            if not Path(value).is_file():
                raise FileNotFoundError(f"Oriented R-CNN {label} does not exist: {value}")
        self.config_path = config_path
        self.checkpoint_path = checkpoint_path
        self.detector_device = device
        object.__setattr__(self, "_detector", None)
        object.__setattr__(self, "_inference_detector", None)
        self.feature_dim = feature_dim
        self.max_proposals = max_proposals
        self.score_threshold = score_threshold
        self.bgr_input = bgr_input
        self.class_names: list[str] = []

    def __deepcopy__(self, memo: dict[int, Any]) -> OrientedRCNNLandmarkProvider:
        # The detector is frozen and external to pi/pi_ref; sharing avoids duplicating a
        # large MMRotate model when GRPO snapshots the trainable policy decoder.
        memo[id(self)] = self
        return self

    def _ensure_detector(self, policy_device: torch.device) -> None:
        if self._detector is not None:
            return
        try:
            import mmrotate  # noqa: F401 - registers rotated components

            try:
                from mmdet.apis import inference_detector, init_detector
            except ImportError:
                from mmrotate.apis import inference_detector, init_detector
        except ImportError as error:
            raise RuntimeError(
                "Oriented R-CNN requires a compatible MMEngine/MMCV/MMDetection/MMRotate "
                "installation; follow docs/oriented_rcnn_xview.md"
            ) from error
        device = self.detector_device
        if device == "auto":
            device = str(policy_device) if policy_device.type == "cuda" else "cpu"
        detector = init_detector(self.config_path, self.checkpoint_path, device=device)
        detector.requires_grad_(False).eval()
        object.__setattr__(self, "_detector", detector)
        object.__setattr__(self, "_inference_detector", inference_detector)
        self.class_names = _model_class_names(detector)

    @torch.no_grad()
    def forward(self, batch: StepBatch) -> LandmarkBatch:
        self._ensure_detector(batch.rgb.device)
        rows: list[tuple[torch.Tensor, torch.Tensor, list[str]]] = []
        for rgb in batch.rgb:
            image = (
                rgb.detach()
                .float()
                .clamp(0, 1)
                .mul(255)
                .byte()
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
            if self.bgr_input:
                image = image[..., ::-1].copy()
            result = self._inference_detector(self._detector, image)
            detected = _modern_detections(result)
            raw_boxes, scores, class_ids = detected or _legacy_detections(result)
            boxes = _oriented_boxes_to_xyxy(raw_boxes)
            keep = torch.isfinite(boxes).all(-1) & torch.isfinite(scores)
            keep &= scores >= self.score_threshold
            height, width = image.shape[:2]
            boxes[:, 0::2].clamp_(0, width - 1)
            boxes[:, 1::2].clamp_(0, height - 1)
            keep &= (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            selected = torch.where(keep)[0]
            if selected.numel():
                order = scores[selected].argsort(descending=True)[: self.max_proposals]
                selected = selected[order]
            boxes = boxes[selected]
            ids = class_ids[selected].tolist()
            labels = [
                self.class_names[class_id]
                if 0 <= class_id < len(self.class_names)
                else f"class_{class_id}"
                for class_id in ids
            ]
            features = (
                torch.stack([deterministic_feature(label, self.feature_dim) for label in labels])
                if labels
                else torch.zeros(0, self.feature_dim)
            )
            rows.append((boxes, features, labels))

        padded = max(1, max((row[0].shape[0] for row in rows), default=0))
        device = batch.rgb.device
        boxes = torch.zeros(len(rows), padded, 4, device=device)
        features = torch.zeros(len(rows), padded, self.feature_dim, device=device)
        mask = torch.zeros(len(rows), padded, dtype=torch.bool, device=device)
        labels = []
        for row, (row_boxes, row_features, row_labels) in enumerate(rows):
            count = row_boxes.shape[0]
            if count:
                boxes[row, :count] = row_boxes.to(device)
                features[row, :count] = row_features.to(device)
                mask[row, :count] = True
            labels.append(row_labels)
        return LandmarkBatch(boxes=boxes, features=features, mask=mask, labels=labels)


def build_landmark_provider(config: ProjectConfig) -> LandmarkProvider:
    model = config.model
    if model.landmark_backend == "cached":
        return PrecomputedLandmarkProvider()
    if model.landmark_backend == "oriented_rcnn":
        return OrientedRCNNLandmarkProvider(
            model.oriented_rcnn_config,
            model.oriented_rcnn_checkpoint,
            feature_dim=config.data.proposal_dim,
            max_proposals=config.data.max_proposals,
            score_threshold=model.oriented_rcnn_score_threshold,
            device=model.oriented_rcnn_device,
            bgr_input=model.oriented_rcnn_bgr_input,
        )
    raise ValueError(f"Unsupported landmark backend: {model.landmark_backend}")


@dataclass(slots=True)
class GroundingResult:
    boxes: torch.Tensor
    labels: list[str]


class SparseGroundingProvider(nn.Module, ABC):
    """Frozen instruction-conditioned grounding invoked only after DTA Top-K routing."""

    @abstractmethod
    def forward(
        self,
        rgb: torch.Tensor,
        instruction: str,
        cached_boxes: torch.Tensor,
        cached_labels: list[str],
    ) -> GroundingResult: ...


class CachedSparseGroundingProvider(SparseGroundingProvider):
    """Use cached Grounding-DINO results; current proposals are the safe fallback."""

    def forward(
        self,
        rgb: torch.Tensor,
        instruction: str,
        cached_boxes: torch.Tensor,
        cached_labels: list[str],
    ) -> GroundingResult:
        del rgb, instruction
        return GroundingResult(cached_boxes, cached_labels)


class HFGroundingDINOProvider(SparseGroundingProvider):
    """Optional frozen Hugging Face Grounding DINO adapter for selected RGB frames."""

    def __init__(
        self,
        model_name: str = "IDEA-Research/grounding-dino-base",
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as error:
            raise RuntimeError("Grounding DINO requires `pip install -e '.[hf]'`") from error
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name)
        self.model.requires_grad_(False).eval()
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

    @torch.no_grad()
    def forward(
        self,
        rgb: torch.Tensor,
        instruction: str,
        cached_boxes: torch.Tensor,
        cached_labels: list[str],
    ) -> GroundingResult:
        del cached_boxes, cached_labels
        device = next(self.model.parameters()).device
        image = rgb.detach().cpu().permute(1, 2, 0).numpy()
        inputs = self.processor(images=image, text=instruction, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        outputs = self.model(**inputs)
        height, width = rgb.shape[-2:]
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[(height, width)],
        )[0]
        labels = [str(label) for label in results.get("text_labels", results.get("labels", []))]
        return GroundingResult(results["boxes"].to(rgb.device), labels)
