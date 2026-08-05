from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn

from ..config import ModelConfig


class DecoderContextFusion(nn.Module):
    """Explicit Fuse_dec implementation with distinct instruction/state/memory/LOC segments."""

    NAV, OBS, HIS, RAG, LOC = range(5)

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.markers = nn.Parameter(torch.empty(5, hidden_dim))
        self.segments = nn.Embedding(5, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        nn.init.normal_(self.markers, std=0.02)

    def _segment(self, tokens: torch.Tensor, segment: int) -> torch.Tensor:
        return tokens + self.segments.weight[segment]

    def forward(
        self,
        instruction_tokens: torch.Tensor,
        instruction_mask: torch.Tensor,
        temporal_state: torch.Tensor,
        history_context: torch.Tensor,
        prompt_tokens: torch.Tensor,
        prompt_mask: torch.Tensor,
        loc_cue: torch.Tensor,
        loc_active: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = temporal_state.shape[0]
        ones = torch.ones((batch, 1), dtype=torch.bool, device=temporal_state.device)
        nav_marker = self.markers[self.NAV].expand(batch, 1, -1)
        obs_marker = self.markers[self.OBS].expand(batch, 1, -1)
        his_marker = self.markers[self.HIS].expand(batch, 1, -1)
        rag_marker = self.markers[self.RAG].expand(batch, 1, -1)
        loc_marker = self.markers[self.LOC].expand(batch, 1, -1)
        has_prompt = prompt_mask.any(-1, keepdim=True)
        has_loc = loc_active[:, None]
        tokens = torch.cat(
            [
                self._segment(nav_marker, self.NAV),
                self._segment(instruction_tokens, self.NAV),
                self._segment(obs_marker, self.OBS),
                self._segment(temporal_state[:, None], self.OBS),
                self._segment(his_marker, self.HIS),
                self._segment(history_context[:, None], self.HIS),
                self._segment(rag_marker, self.RAG),
                self._segment(prompt_tokens, self.RAG),
                self._segment(loc_marker, self.LOC),
                self._segment(loc_cue[:, None], self.LOC),
            ],
            dim=1,
        )
        mask = torch.cat(
            [
                ones,
                instruction_mask,
                ones,
                ones,
                ones,
                ones,
                has_prompt,
                prompt_mask,
                has_loc,
                has_loc,
            ],
            dim=1,
        )
        return self.norm(tokens), mask


class ActionDecoder(nn.Module, ABC):
    @abstractmethod
    def forward(self, context: torch.Tensor, mask: torch.Tensor) -> torch.Tensor: ...


class LightweightActionDecoder(ActionDecoder):
    def __init__(self, config: ModelConfig, num_actions: int) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.decoder_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=config.decoder_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(
            layer, num_layers=config.decoder_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(config.hidden_dim)
        self.action_head = nn.Linear(config.hidden_dim, num_actions)

    def forward(self, context: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = self.norm(self.decoder(context, src_key_padding_mask=~mask))
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(1) / weights.sum(1).clamp_min(1)
        return self.action_head(pooled)


class QwenVLActionDecoder(ActionDecoder):
    """LoRA action decoder over fused soft tokens using Qwen2.5-VL's language stack."""

    def __init__(self, config: ModelConfig, num_actions: int) -> None:
        super().__init__()
        try:
            from peft import LoraConfig, get_peft_model
            from transformers import Qwen2_5_VLForConditionalGeneration
        except ImportError as error:
            raise RuntimeError("qwen2_5_vl backend requires `pip install -e '.[hf]'`") from error
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config.decoder_name,
            torch_dtype="auto",
            low_cpu_mem_usage=True,
        )
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        adapter = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        self.model = get_peft_model(model, adapter)
        text_config = getattr(self.model.config, "text_config", self.model.config)
        qwen_dim = int(text_config.hidden_size)
        self.context_projection = nn.Linear(config.hidden_dim, qwen_dim)
        self.action_head = nn.Linear(qwen_dim, num_actions)

    def forward(self, context: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        embeddings = self.context_projection(context)
        outputs = self.model(
            inputs_embeds=embeddings,
            attention_mask=mask.long(),
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden = outputs.hidden_states[-1]
        last_index = mask.long().sum(-1).clamp_min(1) - 1
        pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last_index]
        return self.action_head(pooled)


def build_action_decoder(config: ModelConfig, num_actions: int) -> ActionDecoder:
    if config.decoder_backend == "lightweight":
        return LightweightActionDecoder(config, num_actions)
    if config.decoder_backend == "qwen2_5_vl":
        return QwenVLActionDecoder(config, num_actions)
    raise ValueError(f"Unsupported decoder backend: {config.decoder_backend}")
