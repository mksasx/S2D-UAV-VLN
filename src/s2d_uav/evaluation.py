from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch

from .config import ProjectConfig
from .envs.base import NavigationEnv, observation_to_batch
from .metrics import AggregateMetrics, aggregate_metrics, episode_metrics
from .models.policy import SemanticDecisionPolicy
from .protocols import get_protocol
from .rollout import EnvFactory


@torch.no_grad()
def evaluate_policy(
    config: ProjectConfig,
    policy: SemanticDecisionPolicy,
    env_factory: EnvFactory,
    device: torch.device,
    episodes: int,
    output_path: str | Path | None = None,
    artifact_hashes: dict[str, str] | None = None,
) -> AggregateMetrics:
    if episodes < 1:
        raise ValueError("episodes must be positive")
    policy.eval()
    protocol = get_protocol(config.evaluation.protocol)
    records = []
    per_episode = []
    stop_action = config.data.actions.index("STOP")
    for index in range(episodes):
        seed = config.seed + index
        env: NavigationEnv = env_factory(config, seed, None)
        try:
            if env.action_names != config.data.actions:
                raise ValueError("Environment action order differs from data.actions")
            observation = env.reset(seed=seed)
            state = policy.new_states(1)
            distances = [observation.distance_to_goal]
            actions = []
            loc_events = []
            stopped = False
            episode_ended = False
            termination_reason = "horizon"
            last_info = {}
            for _ in range(config.evaluation.max_steps):
                batch = observation_to_batch(observation, config.data.proposal_dim, device)
                output = policy.forward_step(batch, state)
                action = int(output.logits.argmax(-1)[0])
                actions.append(action)
                if bool(output.loc_active[0]):
                    loc_events.append(
                        {"step": len(actions) - 1, "frontier": output.loc_frontier_ids[0]}
                    )
                transition = env.step(action)
                last_info = transition.info
                observation = transition.observation
                distances.append(observation.distance_to_goal)
                if transition.terminated or transition.truncated:
                    stopped = bool(transition.info.get("stopped", action == stop_action))
                    episode_ended = True
                    termination_reason = str(
                        transition.info.get(
                            "termination_reason",
                            "terminated" if transition.terminated else "truncated",
                        )
                    )
                    break
            else:
                episode_ended = True
            metrics = episode_metrics(
                observation.episode_id,
                distances,
                stopped,
                config.evaluation.success_radius,
                protocol,
                episode_ended,
            )
            per_episode.append(metrics)
            records.append(
                {
                    **asdict(metrics),
                    "instruction": observation.instruction,
                    "actions": [config.data.actions[action] for action in actions],
                    "distances": distances,
                    "loc_events": loc_events,
                    "protocol": protocol.name,
                    "scene": last_info.get("scene"),
                    "termination_reason": termination_reason,
                    "adapter_metrics": last_info.get(
                        "paper_metrics", last_info.get("official_metrics")
                    ),
                }
            )
        finally:
            env.close()
    aggregate = aggregate_metrics(per_episode)
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        summary = destination.with_suffix(".metrics.json")
        summary_document = {
            **aggregate.to_dict(),
            "protocol": protocol.name,
            "max_steps": config.evaluation.max_steps,
            "success_radius": config.evaluation.success_radius,
            "artifact_sha256": artifact_hashes or {},
        }
        summary.write_text(json.dumps(summary_document, indent=2) + "\n", encoding="utf-8")
    return aggregate
