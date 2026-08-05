from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class ConvVisualEncoder(nn.Module):
    def __init__(self, channels: tuple[int, ...], hidden_dim: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        input_channels = 3
        for output_channels in channels:
            layers.extend(
                [
                    nn.Conv2d(input_channels, output_channels, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(min(8, output_channels), output_channels),
                    nn.GELU(),
                ]
            )
            input_channels = output_channels
        self.backbone = nn.Sequential(*layers)
        self.projection = nn.Linear(input_channels, hidden_dim)

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feature_map = self.backbone(rgb)
        pooled = feature_map.mean(dim=(-2, -1))
        feature = self.projection(pooled)
        return feature, F.normalize(feature, dim=-1)


class TextEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int,
        layers: int,
        heads: int,
        dropout: float,
        max_positions: int = 512,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.position = nn.Embedding(max_positions, hidden_dim)
        block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(block, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, token_ids: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)[None]
        tokens = self.embedding(token_ids) * math.sqrt(self.embedding.embedding_dim)
        tokens = tokens + self.position(positions.clamp_max(self.position.num_embeddings - 1))
        tokens = self.norm(self.encoder(tokens, src_key_padding_mask=~mask))
        weights = mask.unsqueeze(-1).to(tokens.dtype)
        pooled = (tokens * weights).sum(1) / weights.sum(1).clamp_min(1)
        return tokens, pooled


class SemanticSpatialFusion(nn.Module):
    def __init__(self, hidden_dim: int, proposal_dim: int) -> None:
        super().__init__()
        self.object_projection = nn.Linear(proposal_dim + 5, hidden_dim)
        self.query_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key_projection = nn.Linear(proposal_dim + 5, hidden_dim, bias=False)
        self.base_projection = nn.Linear(hidden_dim, hidden_dim)
        self.unknown_spatial = nn.Parameter(torch.zeros(5))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        base: torch.Tensor,
        instruction: torch.Tensor,
        proposal_features: torch.Tensor,
        spatial_codes: torch.Tensor,
        proposal_mask: torch.Tensor,
        valid_depth: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        unknown = self.unknown_spatial.view(1, 1, 5).expand_as(spatial_codes)
        spatial = torch.where(valid_depth.unsqueeze(-1), spatial_codes, unknown)
        objects = torch.cat([proposal_features, spatial], dim=-1)
        scores = torch.einsum(
            "bd,bkd->bk", self.query_projection(instruction), self.key_projection(objects)
        ) / math.sqrt(instruction.shape[-1])
        scores = scores.masked_fill(~proposal_mask, torch.finfo(scores.dtype).min)
        has_objects = proposal_mask.any(-1)
        relevance = torch.zeros_like(scores)
        if has_objects.any():
            relevance[has_objects] = scores[has_objects].softmax(-1)
        residual = torch.einsum("bk,bkd->bd", relevance, self.object_projection(objects))
        grounded = self.norm(self.base_projection(base) + residual)
        return grounded, relevance
