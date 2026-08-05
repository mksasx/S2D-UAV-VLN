from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .checkpoint import save_checkpoint
from .config import ProjectConfig
from .distributed import DistributedContext
from .envs.base import observation_to_batch
from .losses import behavior_cloning_loss, group_normalized_advantages, grpo_loss
from .models.policy import SemanticDecisionPolicy
from .rollout import RolloutCollector, RolloutTrajectory
from .types import TrajectoryBatch
from .utils import autocast_context, cosine_warmup_multiplier


def _trainable_parameter_groups(model: nn.Module, config: ProjectConfig) -> list[dict]:
    lora, fusion = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (lora if "lora_" in name.lower() else fusion).append(parameter)
    groups = []
    if fusion:
        groups.append({"params": fusion, "lr": config.training.fusion_lr, "name": "fusion"})
    if lora:
        groups.append({"params": lora, "lr": config.training.lora_lr, "name": "lora"})
    if not groups:
        raise ValueError("Model has no trainable parameters")
    return groups


class BCTrainer:
    def __init__(
        self,
        config: ProjectConfig,
        model: SemanticDecisionPolicy,
        device: torch.device,
        distributed: DistributedContext | None = None,
    ) -> None:
        self.config = config
        self.model = model.to(device)
        self.device = device
        self.distributed = distributed or DistributedContext()
        self.optimizer = torch.optim.AdamW(
            _trainable_parameter_groups(model, config), weight_decay=config.training.weight_decay
        )
        self.scheduler: torch.optim.lr_scheduler.LambdaLR | None = None
        self.global_step = 0

    def fit(
        self, train_loader: DataLoader, val_loader: DataLoader | None = None
    ) -> dict[str, float]:
        total_steps = len(train_loader) * self.config.training.bc_epochs
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda step: cosine_warmup_multiplier(
                step, total_steps=total_steps, warmup_ratio=self.config.training.warmup_ratio
            ),
        )
        output_dir = Path(self.config.runtime.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        best_loss = float("inf")
        final_metrics: dict[str, float] = {}
        for epoch in range(1, self.config.training.bc_epochs + 1):
            sampler = getattr(train_loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            train_loss = self._train_epoch(train_loader, epoch)
            val_loss = self.evaluate_loss(val_loader) if val_loader is not None else train_loss
            val_loss = self.distributed.mean(val_loss, self.device)
            final_metrics = {"train_loss": train_loss, "val_loss": val_loss}
            if self.distributed.is_main:
                print(json.dumps({"stage": "bc", "epoch": epoch, **final_metrics}))
                checkpoint_dir = output_dir / "checkpoints"
                if epoch % self.config.runtime.save_every == 0:
                    save_checkpoint(
                        checkpoint_dir / f"epoch-{epoch:03d}.pt",
                        self.model,
                        self.config,
                        epoch=epoch,
                        global_step=self.global_step,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        metrics=final_metrics,
                    )
                if val_loss < best_loss:
                    best_loss = val_loss
                    save_checkpoint(
                        checkpoint_dir / "best.pt",
                        self.model,
                        self.config,
                        epoch=epoch,
                        global_step=self.global_step,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        metrics=final_metrics,
                    )
        return final_metrics

    def _train_epoch(self, loader: DataLoader, epoch: int) -> float:
        self.model.train()
        total_loss, batches = 0.0, 0
        for batch_index, batch in enumerate(loader, 1):
            if not isinstance(batch, TrajectoryBatch):
                raise TypeError("BC loader must return TrajectoryBatch")
            batch = batch.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            with autocast_context(self.device, self.config.runtime.precision):
                logits, _ = self.model.forward_trajectory(batch)
                loss = behavior_cloning_loss(logits, batch.actions, batch.valid_steps)
            loss.backward()
            self.distributed.average_gradients(self.model)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training.grad_clip)
            self.optimizer.step()
            assert self.scheduler is not None
            self.scheduler.step()
            self.global_step += 1
            total_loss += float(loss.detach())
            batches += 1
            if self.distributed.is_main and batch_index % self.config.runtime.log_every == 0:
                print(
                    json.dumps(
                        {
                            "stage": "bc",
                            "epoch": epoch,
                            "step": self.global_step,
                            "loss": float(loss.detach()),
                            "lr": [group["lr"] for group in self.optimizer.param_groups],
                        }
                    )
                )
        return self.distributed.mean(total_loss / max(batches, 1), self.device)

    @torch.no_grad()
    def evaluate_loss(self, loader: DataLoader | None) -> float:
        if loader is None:
            return float("nan")
        self.model.eval()
        total_loss, batches = 0.0, 0
        for batch in loader:
            batch = batch.to(self.device)
            logits, _ = self.model.forward_trajectory(batch)
            total_loss += float(behavior_cloning_loss(logits, batch.actions, batch.valid_steps))
            batches += 1
        return total_loss / max(batches, 1)


class GRPOTrainer:
    def __init__(
        self,
        config: ProjectConfig,
        model: SemanticDecisionPolicy,
        collector: RolloutCollector,
        device: torch.device,
        distributed: DistributedContext | None = None,
    ) -> None:
        self.config = config
        self.model = model.to(device)
        self.reference = copy.deepcopy(model).to(device).eval()
        self.reference.requires_grad_(False)
        self.collector = collector
        self.device = device
        self.distributed = distributed or DistributedContext()
        self.optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=config.training.grpo_lr,
            weight_decay=config.training.weight_decay,
        )
        self.global_step = 0

    def fit(self, groups_per_epoch: int) -> dict[str, float]:
        output_dir = Path(self.config.runtime.output_dir)
        checkpoint_dir = output_dir / "checkpoints"
        final_metrics: dict[str, float] = {}
        for epoch in range(1, self.config.training.grpo_epochs + 1):
            epoch_metrics = []
            for group_index in range(groups_per_epoch):
                seed = (
                    self.config.seed
                    + self.distributed.rank * 1_000_000
                    + epoch * 10_000
                    + group_index
                )
                trajectories = self.collector.collect_group(seed)
                for _ in range(self.config.training.updates_per_rollout):
                    metrics = self._update(trajectories)
                    epoch_metrics.append(metrics)
                if (
                    self.distributed.is_main
                    and (group_index + 1) % self.config.runtime.log_every == 0
                ):
                    print(
                        json.dumps(
                            {"stage": "grpo", "epoch": epoch, "group": group_index + 1, **metrics}
                        )
                    )
            final_metrics = {
                key: sum(item[key] for item in epoch_metrics) / max(len(epoch_metrics), 1)
                for key in ("loss", "return", "kl", "clip_fraction")
            }
            final_metrics = {
                key: self.distributed.mean(value, self.device)
                for key, value in final_metrics.items()
            }
            if self.distributed.is_main:
                print(json.dumps({"stage": "grpo", "epoch": epoch, **final_metrics}))
                if epoch % self.config.runtime.save_every == 0:
                    save_checkpoint(
                        checkpoint_dir / f"grpo-epoch-{epoch:03d}.pt",
                        self.model,
                        self.config,
                        epoch=epoch,
                        global_step=self.global_step,
                        optimizer=self.optimizer,
                        metrics=final_metrics,
                    )
                    save_checkpoint(
                        checkpoint_dir / "best.pt",
                        self.model,
                        self.config,
                        epoch=epoch,
                        global_step=self.global_step,
                        optimizer=self.optimizer,
                        metrics=final_metrics,
                    )
        return final_metrics

    def _replay_group(self, trajectories: list[RolloutTrajectory]):
        current_rows, reference_rows = [], []
        max_steps = max(len(item.actions) for item in trajectories)
        group = len(trajectories)
        actions = torch.zeros((group, max_steps), dtype=torch.long, device=self.device)
        old_log_probs = torch.zeros((group, max_steps), device=self.device)
        mask = torch.zeros((group, max_steps), dtype=torch.bool, device=self.device)
        for row, trajectory in enumerate(trajectories):
            states = self.model.new_states(1)
            current_logits, reference_logits = [], []
            for observation in trajectory.observations:
                batch = observation_to_batch(
                    observation, self.config.data.proposal_dim, self.device
                )
                output = self.model.forward_step(batch, states)
                current_logits.append(output.logits[0])
                with torch.no_grad():
                    reference_logits.append(
                        self.reference.decode_context(
                            output.context_tokens.detach(), output.context_mask
                        )[0]
                    )
            count = len(current_logits)
            if count == 0:
                raise ValueError("GRPO trajectory contains no decisions")
            padding = max_steps - count
            current_rows.append(
                torch.stack(current_logits).new_zeros((max_steps, current_logits[0].numel()))
            )
            reference_rows.append(
                torch.stack(reference_logits).new_zeros((max_steps, reference_logits[0].numel()))
            )
            current_rows[-1][:count] = torch.stack(current_logits)
            reference_rows[-1][:count] = torch.stack(reference_logits)
            actions[row, :count] = torch.tensor(trajectory.actions, device=self.device)
            old_log_probs[row, :count] = torch.tensor(
                trajectory.old_action_log_probs, device=self.device
            )
            mask[row, :count] = True
            del padding
        return (
            torch.stack(current_rows),
            torch.stack(reference_rows),
            actions,
            mask,
            old_log_probs,
        )

    def _update(self, trajectories: list[RolloutTrajectory]) -> dict[str, float]:
        if len(trajectories) != self.config.training.grpo_group_size:
            raise ValueError("Rollout group size differs from training.grpo_group_size")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        current, reference, actions, valid, old_log_probs = self._replay_group(trajectories)
        returns = torch.tensor(
            [item.discounted_return for item in trajectories], device=self.device
        )
        advantages = group_normalized_advantages(returns, self.config.training.advantage_epsilon)
        output = grpo_loss(
            current,
            reference,
            actions,
            valid,
            old_log_probs,
            advantages,
            self.config.training.clip_ratio,
            self.config.training.kl_beta,
        )
        output.loss.backward()
        self.distributed.average_gradients(self.model)
        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training.grad_clip)
        self.optimizer.step()
        self.global_step += 1
        return {
            "loss": float(output.loss.detach()),
            "return": float(returns.mean()),
            "kl": float(output.kl),
            "clip_fraction": float(output.clip_fraction),
        }
