from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import torch
from torch import nn

from ..perception import CachedSparseGroundingProvider, SparseGroundingProvider
from ..prompts import PromptCatalog
from ..tokenizer import HashTokenizer
from .geometry import landmark_spatial_codes
from .topology import DynamicTopology


@dataclass(slots=True)
class HistoryItem:
    time: int
    state: torch.Tensor
    description: str
    labels: list[str]
    spatial_codes: torch.Tensor
    rgb: torch.Tensor | None = None
    depth: torch.Tensor | None = None
    intrinsics: torch.Tensor | None = None
    camera_to_body: torch.Tensor | None = None
    cached_boxes: torch.Tensor | None = None


@dataclass(slots=True)
class PolicyState:
    topology: DynamicTopology
    history_size: int
    history: deque[HistoryItem] = field(default_factory=deque)
    step: int = 0

    def append(self, item: HistoryItem) -> None:
        self.history.append(item)
        while len(self.history) > self.history_size:
            self.history.popleft()
        self.step += 1


class DynamicTemporalAggregation(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        keyframes: int,
        aggregation: str = "dta",
        sparse_grounding: bool = True,
    ) -> None:
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.keyframes = keyframes
        self.aggregation = aggregation
        self.sparse_grounding = sparse_grounding

    def forward(
        self,
        current: torch.Tensor,
        instruction: torch.Tensor,
        states: list[PolicyState],
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[list[int]]]:
        filtered, aggregated = [], []
        all_weights: list[torch.Tensor] = []
        selections: list[list[int]] = []
        for row, state in enumerate(states):
            if not state.history:
                context = current[row].new_zeros(current.shape[-1])
                weights = current[row].new_empty(0)
                selected: list[int] = []
            else:
                history = torch.stack([item.state for item in state.history])
                if self.aggregation == "none":
                    weights = history.new_zeros(history.shape[0])
                    context = history.new_zeros(history.shape[-1])
                elif self.aggregation == "mean":
                    weights = history.new_full((history.shape[0],), 1 / history.shape[0])
                    context = torch.sum(weights[:, None] * self.value(history), dim=0)
                else:
                    scores = (self.key(history) @ self.query(instruction[row])) / math.sqrt(
                        current.shape[-1]
                    )
                    weights = scores.softmax(0)
                    context = torch.sum(weights[:, None] * self.value(history), dim=0)
                count = (
                    min(self.keyframes, len(state.history))
                    if self.sparse_grounding and self.aggregation != "none"
                    else 0
                )
                # Sparse grounding is a hard, non-differentiable routing decision.
                selected = weights.detach().topk(count).indices.tolist() if count else []
            aggregated.append(context)
            filtered.append(self.norm(current[row] + context))
            all_weights.append(weights)
            selections.append(selected)
        return torch.stack(filtered), torch.stack(aggregated), all_weights, selections


class StructuredPromptEncoder(nn.Module):
    def __init__(
        self,
        tokenizer: HashTokenizer,
        text_encoder: nn.Module,
        prompt_catalog: PromptCatalog,
        grounding_provider: SparseGroundingProvider | None = None,
        sensor_range: float = 200.0,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder
        self.prompt_catalog = prompt_catalog
        self.grounding_provider = grounding_provider or CachedSparseGroundingProvider()
        self.sensor_range = sensor_range

    def _serialize_landmarks(
        self,
        labels: list[str],
        boxes: torch.Tensor,
        spatial_codes: torch.Tensor,
    ) -> str:
        if not labels:
            return "- none"
        values = []
        for index, label in enumerate(labels):
            if index < spatial_codes.shape[0] and index < boxes.shape[0]:
                code = spatial_codes[index].detach().cpu().tolist()
                box = boxes[index].detach().cpu().tolist()
                values.append(
                    self.prompt_catalog.render(
                        "landmark",
                        label=label,
                        x1=f"{box[0]:.1f}",
                        y1=f"{box[1]:.1f}",
                        x2=f"{box[2]:.1f}",
                        y2=f"{box[3]:.1f}",
                        sin_b=f"{code[0]:.3f}",
                        cos_b=f"{code[1]:.3f}",
                        range_norm=f"{code[2]:.3f}",
                        vertical_norm=f"{code[3]:.3f}",
                        box_scale=f"{code[4]:.3f}",
                    )
                )
            else:
                values.append(f"- category={label}; box_xyxy=unknown; spatial=unknown")
        return "\n".join(values)

    def _ground_selected(
        self, item: HistoryItem, instruction: str
    ) -> tuple[list[str], torch.Tensor, torch.Tensor]:
        required = (item.rgb, item.depth, item.intrinsics, item.camera_to_body, item.cached_boxes)
        if any(value is None for value in required):
            boxes = item.spatial_codes.new_zeros((len(item.labels), 4))
            return item.labels, boxes, item.spatial_codes
        assert item.rgb is not None
        assert item.depth is not None
        assert item.intrinsics is not None
        assert item.camera_to_body is not None
        assert item.cached_boxes is not None
        query = self.prompt_catalog.render("grounding_query", instruction=instruction)
        result = self.grounding_provider(item.rgb, query, item.cached_boxes, item.labels)
        if result.boxes.numel() == 0:
            return (
                [],
                item.cached_boxes.new_zeros((0, 4)),
                item.spatial_codes.new_zeros((0, 5)),
            )
        if len(result.labels) != result.boxes.shape[0]:
            result.labels = [
                result.labels[index] if index < len(result.labels) else f"landmark_{index}"
                for index in range(result.boxes.shape[0])
            ]
        mask = torch.ones(result.boxes.shape[0], dtype=torch.bool, device=result.boxes.device)
        codes, _ = landmark_spatial_codes(
            item.depth[None],
            result.boxes[None],
            mask[None],
            item.intrinsics[None],
            item.camera_to_body[None],
            self.sensor_range,
        )
        return result.labels, result.boxes, codes[0]

    def build_prompts(
        self,
        states: list[PolicyState],
        weights: list[torch.Tensor],
        selections: list[list[int]],
        instructions: list[str],
    ) -> list[str]:
        prompts = []
        for state, row_weights, selected, instruction in zip(
            states, weights, selections, instructions, strict=True
        ):
            frames = []
            for rank, history_index in enumerate(selected, 1):
                item = list(state.history)[history_index]
                labels, boxes, spatial_codes = self._ground_selected(item, instruction)
                frames.append(
                    self.prompt_catalog.render(
                        "history_frame",
                        rank=rank,
                        time=item.time,
                        relevance=f"{float(row_weights[history_index].detach()):.4f}",
                        description=item.description,
                        landmarks=self._serialize_landmarks(labels, boxes, spatial_codes),
                    )
                )
            if frames:
                prompts.append(
                    self.prompt_catalog.render("structured_history", frames="\n".join(frames))
                )
            else:
                prompts.append("")
        return prompts

    def forward(
        self,
        states: list[PolicyState],
        weights: list[torch.Tensor],
        selections: list[list[int]],
        instructions: list[str],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        prompts = self.build_prompts(states, weights, selections, instructions)
        ids, mask = self.tokenizer.batch_encode(prompts, device=device)
        tokens, _ = self.text_encoder(ids, mask)
        has_prompt = torch.tensor([bool(text) for text in prompts], device=device)
        mask = mask & has_prompt[:, None]
        tokens = tokens * mask.unsqueeze(-1)
        return tokens, mask, prompts


def describe_observation(
    labels: list[str],
    row: int,
    relevance: torch.Tensor,
    prompt_catalog: PromptCatalog,
) -> str:
    if labels:
        valid_scores = relevance[row, : len(labels)].detach().cpu()
        ordering = valid_scores.argsort(descending=True).tolist()
        landmarks = ", ".join(labels[index] for index in ordering)
    else:
        landmarks = "none"
    return prompt_catalog.render(
        "observation_summary",
        landmarks=landmarks,
    )
