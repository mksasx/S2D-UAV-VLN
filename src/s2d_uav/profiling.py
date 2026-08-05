from __future__ import annotations

import statistics
import time
from typing import Any

import torch

from .config import ProjectConfig
from .envs.base import observation_to_batch
from .models.policy import SemanticDecisionPolicy
from .rollout import EnvFactory


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def profile_policy(
    config: ProjectConfig,
    model: SemanticDecisionPolicy,
    env_factory: EnvFactory,
    device: torch.device,
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    if iterations < 1:
        raise ValueError("iterations must be positive")
    model.eval()
    env = env_factory(config, config.seed, None)
    try:
        observation = env.reset(seed=config.seed)

        def run_once(measure: bool = False) -> float:
            nonlocal observation
            states = model.new_states(1)
            batch = observation_to_batch(observation, config.data.proposal_dim, device)
            if measure:
                _synchronize(device)
                start = time.perf_counter()
            output = model.forward_step(batch, states)
            if measure:
                _synchronize(device)
                elapsed = (time.perf_counter() - start) * 1000
            else:
                elapsed = 0.0
            action = int(output.logits.argmax(-1)[0])
            transition = env.step(action)
            if transition.terminated or transition.truncated:
                observation = env.reset(seed=config.seed)
            else:
                observation = transition.observation
            return elapsed

        for _ in range(warmup):
            run_once()
        _synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        latencies = []
        for _ in range(iterations):
            latencies.append(run_once(measure=True))
    finally:
        env.close()
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    memory = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else None
    ordered = sorted(latencies)
    return {
        "device": str(device),
        "precision": config.runtime.precision,
        "batch_size": 1,
        "warmup": warmup,
        "iterations": iterations,
        "parameters_total": total,
        "parameters_trainable": trainable,
        "latency_ms": {
            "mean": statistics.fmean(latencies),
            "min": min(latencies),
            "max": max(latencies),
            "p50": ordered[int(0.50 * (len(ordered) - 1))],
            "p95": ordered[int(0.95 * (len(ordered) - 1))],
        },
        "peak_gpu_memory_gb": memory,
        "scope": "policy step including state/topology/history update; environment rendering excluded",
    }
