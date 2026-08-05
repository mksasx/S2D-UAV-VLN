from __future__ import annotations

import torch
from torch import nn

from ..config import ProjectConfig
from ..perception import (
    CachedSparseGroundingProvider,
    HFGroundingDINOProvider,
    LandmarkProvider,
    SparseGroundingProvider,
    build_landmark_provider,
)
from ..prompts import PromptCatalog
from ..tokenizer import HashTokenizer
from ..types import PolicyOutput, StepBatch, TrajectoryBatch
from .decoder import DecoderContextFusion, build_action_decoder
from .encoders import ConvVisualEncoder, SemanticSpatialFusion, TextEncoder
from .geometry import landmark_spatial_codes
from .loc import LocalOptimumCognition
from .temporal import (
    DynamicTemporalAggregation,
    HistoryItem,
    PolicyState,
    StructuredPromptEncoder,
    describe_observation,
)
from .topology import DynamicTopology, TopologyEncoder, VisualTopologyFusion


class SemanticDecisionPolicy(nn.Module):
    def __init__(
        self,
        config: ProjectConfig,
        landmark_provider: LandmarkProvider | None = None,
        sparse_grounding_provider: SparseGroundingProvider | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        model = config.model
        self.tokenizer = HashTokenizer(
            config.model.text_vocab_size, config.data.max_instruction_tokens
        )
        self.navigation_tokenizer = HashTokenizer(
            config.model.text_vocab_size, config.prompts.navigation_max_tokens
        )
        self.prompt_catalog = PromptCatalog.load(config.prompts.directory or None)
        self.visual_encoder = ConvVisualEncoder(model.vision_channels, model.hidden_dim)
        self.text_encoder = TextEncoder(
            model.text_vocab_size,
            model.hidden_dim,
            model.text_layers,
            model.text_heads,
            model.decoder_dropout,
        )
        self.semantic_spatial = SemanticSpatialFusion(model.hidden_dim, config.data.proposal_dim)
        self.frontier_projection = nn.Linear(config.data.proposal_dim, model.hidden_dim)
        self.topology_encoder = TopologyEncoder(model.hidden_dim, model.graph_layers)
        self.visual_topology_fusion = VisualTopologyFusion(model.hidden_dim, model.text_heads)
        self.landmark_provider = landmark_provider or build_landmark_provider(config)
        if sparse_grounding_provider is None:
            if model.use_sparse_grounding and model.sparse_grounding_backend == "grounding_dino":
                sparse_grounding_provider = HFGroundingDINOProvider(
                    model.grounding_dino_name,
                    model.grounding_box_threshold,
                    model.grounding_text_threshold,
                )
            else:
                sparse_grounding_provider = CachedSparseGroundingProvider()
        self.dta = DynamicTemporalAggregation(
            model.hidden_dim,
            model.keyframes,
            aggregation=model.history_aggregation,
            sparse_grounding=model.use_sparse_grounding,
        )
        self.prompt_encoder = StructuredPromptEncoder(
            self.tokenizer,
            self.text_encoder,
            self.prompt_catalog,
            grounding_provider=sparse_grounding_provider,
            sensor_range=model.sensor_range,
        )
        self.loc = LocalOptimumCognition(model.hidden_dim, model.loc_epsilon)
        self.context_fusion = DecoderContextFusion(model.hidden_dim)
        self.action_decoder = build_action_decoder(model, len(config.data.actions))
        if model.freeze_vision:
            self.visual_encoder.requires_grad_(False)
        if model.freeze_text:
            self.text_encoder.requires_grad_(False)

    def new_states(self, batch_size: int) -> list[PolicyState]:
        model = self.config.model
        return [
            PolicyState(
                topology=DynamicTopology(
                    merge_radius=model.graph_merge_radius,
                    edge_radius=model.graph_edge_radius,
                    loc_window=model.loc_window,
                ),
                history_size=model.history_size,
            )
            for _ in range(batch_size)
        ]

    def _encode_instructions(self, instructions: list[str], device: torch.device):
        ids, mask = self.tokenizer.batch_encode(instructions, device=device)
        instruction_tokens, pooled = self.text_encoder(ids, mask)
        contract = self.prompt_catalog.navigation_contract(
            self.config.evaluation.protocol,
            self.config.data.actions,
        )
        navigation_prompts = [contract] * len(instructions)
        prompt_ids, prompt_mask = self.navigation_tokenizer.batch_encode(
            navigation_prompts, device=device
        )
        prompt_tokens, _ = self.text_encoder(prompt_ids, prompt_mask)
        tokens = torch.cat([prompt_tokens, instruction_tokens], dim=1)
        combined_mask = torch.cat([prompt_mask, mask], dim=1)
        return tokens, combined_mask, pooled, navigation_prompts

    def decode_context(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.action_decoder(tokens, mask)

    def forward_step(self, batch: StepBatch, states: list[PolicyState]) -> PolicyOutput:
        if len(states) != batch.rgb.shape[0]:
            raise ValueError("State count must match batch size")
        instruction_tokens, instruction_mask, instruction, navigation_prompts = (
            self._encode_instructions(batch.instructions, batch.rgb.device)
        )
        base, _ = self.visual_encoder(batch.rgb)
        landmarks = self.landmark_provider(batch)
        spatial, valid_depth = landmark_spatial_codes(
            batch.depth,
            landmarks.boxes,
            landmarks.mask,
            batch.intrinsics,
            batch.camera_to_body,
            self.config.model.sensor_range,
        )
        semantic_mask = (
            landmarks.mask
            if self.config.model.use_semantic_spatial
            else torch.zeros_like(landmarks.mask)
        )
        grounded, object_relevance = self.semantic_spatial(
            base,
            instruction,
            landmarks.features,
            spatial,
            semantic_mask,
            valid_depth,
        )
        frontier_semantics = self.frontier_projection(batch.frontiers.features)
        for row, state in enumerate(states):
            if not bool(batch.active[row]):
                continue
            frontier_mask = batch.frontiers.mask[row]
            frontier_ids = batch.frontiers.ids[row]
            if len(frontier_ids) != int(frontier_mask.sum()):
                frontier_ids = [
                    f"frontier:{state.step}:{index}" for index in range(int(frontier_mask.sum()))
                ]
            state.topology.update(
                pose=batch.pose[row],
                current_semantic=grounded[row],
                frontier_positions=batch.frontiers.positions[row, frontier_mask],
                frontier_semantics=frontier_semantics[row, frontier_mask],
                frontier_ids=frontier_ids,
            )
        graph_features = [self.topology_encoder(state.topology) for state in states]
        current = self.visual_topology_fusion(grounded, graph_features)
        temporal, history_context, history_weights, selected = self.dta(
            current, instruction, states
        )
        prompt_tokens, prompt_mask, prompts = self.prompt_encoder(
            states, history_weights, selected, batch.instructions, batch.rgb.device
        )
        loc_cue, loc_active, loc_ids = self.loc(instruction, states, graph_features)
        if not self.config.model.use_loc:
            loc_cue = torch.zeros_like(loc_cue)
            loc_active = torch.zeros_like(loc_active)
            loc_ids = [None] * len(loc_ids)
        loc_contexts = [
            self.prompt_catalog.loc_status(bool(active), frontier)
            for active, frontier in zip(loc_active.tolist(), loc_ids, strict=True)
        ]
        context_tokens, context_mask = self.context_fusion(
            instruction_tokens,
            instruction_mask,
            temporal,
            history_context,
            prompt_tokens,
            prompt_mask,
            loc_cue,
            loc_active,
        )
        logits = self.decode_context(context_tokens, context_mask)
        if batch.action_mask is not None:
            if batch.action_mask.shape != logits.shape:
                raise ValueError(
                    f"action_mask shape {tuple(batch.action_mask.shape)} != logits {tuple(logits.shape)}"
                )
            reachable = batch.action_mask.any(-1)
            if not reachable[batch.active].all():
                raise ValueError("Each active policy step must have at least one reachable action")
            safe_mask = batch.action_mask | (~batch.active[:, None])
            logits = logits.masked_fill(~safe_mask, torch.finfo(logits.dtype).min)
        for row, state in enumerate(states):
            if not bool(batch.active[row]):
                continue
            mask = landmarks.mask[row]
            state.append(
                HistoryItem(
                    time=state.step,
                    state=current[row],
                    description=describe_observation(
                        landmarks.labels[row], row, object_relevance, self.prompt_catalog
                    ),
                    labels=landmarks.labels[row],
                    spatial_codes=spatial[row, mask],
                    rgb=batch.rgb[row].detach(),
                    depth=batch.depth[row].detach(),
                    intrinsics=batch.intrinsics[row].detach(),
                    camera_to_body=batch.camera_to_body[row].detach(),
                    cached_boxes=landmarks.boxes[row, mask].detach(),
                )
            )
        return PolicyOutput(
            logits=logits,
            context_tokens=context_tokens,
            context_mask=context_mask,
            history_weights=history_weights,
            selected_history=selected,
            loc_active=loc_active,
            loc_frontier_ids=loc_ids,
            structured_prompts=prompts,
            navigation_prompts=navigation_prompts,
            loc_contexts=loc_contexts,
        )

    def forward_trajectory(self, batch: TrajectoryBatch) -> tuple[torch.Tensor, list[PolicyOutput]]:
        states = self.new_states(batch.batch_size)
        logits, outputs = [], []
        for time in range(batch.steps):
            output = self.forward_step(batch.step(time), states)
            logits.append(output.logits)
            outputs.append(output)
        return torch.stack(logits, dim=1), outputs
