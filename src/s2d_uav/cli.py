from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .aggregate import aggregate_seed_files
from .checkpoint import load_checkpoint
from .config import ProjectConfig, load_config
from .data.dataset import VLNTrajectoryDataset, collate_trajectories
from .data.normalize import normalize_dataset
from .data.toy import generate_toy_dataset
from .distributed import DistributedContext, initialize_distributed
from .envs.base import NavigationEnv
from .envs.factory import ConfiguredEnvFactory
from .envs.wrappers import GaussianRGBNoiseEnv
from .evaluation import evaluate_policy
from .models.policy import SemanticDecisionPolicy
from .profiling import profile_policy
from .rewards import FrozenCLIPRewardEncoder, SharedSpaceRewardEncoder
from .rollout import EnvFactory, RolloutCollector
from .trainers import BCTrainer, GRPOTrainer
from .utils import resolve_device, seed_everything, sha256_file, sha256_json


def _base_config_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="YAML configuration file")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Dotted key=value overrides, e.g. runtime.output_dir=runs/test",
    )


def _factory(spec: str | None) -> EnvFactory:
    return ConfiguredEnvFactory(spec)


def _device(config: ProjectConfig, distributed: DistributedContext | None = None) -> torch.device:
    if distributed and distributed.enabled and torch.cuda.is_available():
        return torch.device("cuda", distributed.local_rank)
    return resolve_device(config.runtime.device)


def _loader(
    config: ProjectConfig,
    manifest: str,
    *,
    shuffle: bool,
    distributed: DistributedContext,
) -> DataLoader:
    dataset = VLNTrajectoryDataset(manifest, config.data)
    sampler = (
        DistributedSampler(dataset, shuffle=shuffle, seed=config.seed)
        if distributed.enabled
        else None
    )
    return DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=config.data.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_trajectories,
        persistent_workers=config.data.num_workers > 0,
    )


def command_make_toy_data(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.overrides)
    counts = generate_toy_dataset(args.output, config, args.train_episodes, args.val_episodes)
    print(json.dumps({"output": str(Path(args.output).resolve()), **counts}, indent=2))
    return 0


def command_normalize(args: argparse.Namespace) -> int:
    count = normalize_dataset(args.input, args.output, args.format)
    print(json.dumps({"episodes": count, "output": str(Path(args.output).resolve())}))
    return 0


def command_train_bc(args: argparse.Namespace) -> int:
    distributed = initialize_distributed()
    try:
        config = load_config(args.config, args.overrides)
        device = _device(config, distributed)
        seed_everything(config.seed + distributed.rank, config.runtime.deterministic)
        model = SemanticDecisionPolicy(config)
        train_loader = _loader(
            config, config.data.train_manifest, shuffle=True, distributed=distributed
        )
        val_loader = None
        val_path = Path(config.data.val_manifest)
        rooted_val_path = Path(config.data.root) / val_path
        if val_path.exists() or rooted_val_path.exists():
            val_loader = _loader(
                config, config.data.val_manifest, shuffle=False, distributed=distributed
            )
        trainer = BCTrainer(config, model, device, distributed)
        trainer.fit(train_loader, val_loader)
    finally:
        distributed.close()
    return 0


def command_train_grpo(args: argparse.Namespace) -> int:
    distributed = initialize_distributed()
    try:
        config = load_config(args.config, args.overrides)
        device = _device(config, distributed)
        seed_everything(config.seed + distributed.rank, config.runtime.deterministic)
        model = SemanticDecisionPolicy(config).to(device)
        load_checkpoint(args.bc_checkpoint, model, map_location=device)
        encoder_choice = args.reward_encoder
        if encoder_choice == "auto":
            encoder_choice = "clip" if config.model.decoder_backend == "qwen2_5_vl" else "shared"
        reward_encoder = (
            FrozenCLIPRewardEncoder(args.clip_model)
            if encoder_choice == "clip"
            else SharedSpaceRewardEncoder(config.model.hidden_dim)
        )
        env_factory = _factory(args.env_factory)
        collector = RolloutCollector(config, model, reward_encoder, env_factory, device)
        trainer = GRPOTrainer(config, model, collector, device, distributed)
        trainer.fit(args.groups_per_epoch)
    finally:
        if "env_factory" in locals():
            close = getattr(env_factory, "close", None)
            if callable(close):
                close()
        distributed.close()
    return 0


def _resolve_evaluation_episode_count(
    config: ProjectConfig, requested: int | None, available: int | None
) -> int:
    simulator = config.evaluation.simulator
    complete_count = (
        simulator.expected_episode_count if simulator.require_complete_test_set else None
    )
    episodes = requested if requested is not None else complete_count or 100
    if complete_count is not None and episodes != complete_count:
        raise ValueError(
            "The paper-aligned complete OpenFly protocol requires exactly "
            f"{complete_count} episodes, got {episodes}"
        )
    if available is not None and episodes > available:
        raise ValueError(
            f"Requested {episodes} episodes, but the selected OpenFly manifest contains only "
            f"{available}; refusing to repeat episodes"
        )
    return episodes


def command_evaluate(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.overrides)
    device = _device(config)
    seed_everything(config.seed, config.runtime.deterministic)
    model = SemanticDecisionPolicy(config).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    base_env_factory = _factory(args.env_factory)
    env_factory: EnvFactory = base_env_factory
    available_episodes = base_env_factory.evaluation_episode_count(config)
    episodes = _resolve_evaluation_episode_count(
        config, args.episodes, available_episodes
    )
    if args.rgb_noise_sigma > 0:
        clean_factory = base_env_factory

        def env_factory(
            project_config: ProjectConfig, seed: int, episode_id: str | None
        ) -> NavigationEnv:
            clean = clean_factory(project_config, seed, episode_id)
            noise_seed = args.noise_seed + seed - project_config.seed
            return GaussianRGBNoiseEnv(clean, args.rgb_noise_sigma, noise_seed)

    artifacts = {
        "project_config_source": sha256_file(args.config),
        "project_config_resolved": sha256_json(config.to_dict()),
        "policy_checkpoint": sha256_file(args.checkpoint),
    }
    if config.model.landmark_backend == "oriented_rcnn":
        artifacts["oriented_rcnn_config"] = sha256_file(config.model.oriented_rcnn_config)
        artifacts["oriented_rcnn_checkpoint"] = sha256_file(
            config.model.oriented_rcnn_checkpoint
        )
    try:
        metrics = evaluate_policy(
            config,
            model,
            env_factory,
            device,
            episodes,
            args.output,
            artifacts,
        )
    finally:
        base_env_factory.close()
    print(json.dumps(metrics.to_dict(), indent=2))
    return 0


def command_aggregate_seeds(args: argparse.Namespace) -> int:
    summary = aggregate_seed_files(args.inputs)
    document = json.dumps(summary, indent=2)
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(document + "\n", encoding="utf-8")
    print(document)
    return 0


def command_profile(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.overrides)
    device = _device(config)
    seed_everything(config.seed, config.runtime.deterministic)
    model = SemanticDecisionPolicy(config).to(device)
    if args.checkpoint:
        load_checkpoint(args.checkpoint, model, map_location=device)
    env_factory = _factory(args.env_factory)
    try:
        report = profile_policy(
            config,
            model,
            env_factory,
            device,
            args.warmup,
            args.iterations,
        )
    finally:
        env_factory.close()
    document = json.dumps(report, indent=2)
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(document + "\n", encoding="utf-8")
    print(document)
    return 0


def command_infer(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.overrides)
    device = _device(config)
    seed_everything(config.seed, config.runtime.deterministic)
    model = SemanticDecisionPolicy(config).to(device).eval()
    load_checkpoint(args.checkpoint, model, map_location=device)
    env_factory = _factory(args.env_factory)
    env = env_factory(config, config.seed, args.episode_id)
    try:
        observation = env.reset(seed=config.seed, episode_id=args.episode_id)
        state = model.new_states(1)
        trace = []
        navigation_prompt = None
        with torch.no_grad():
            for time in range(config.evaluation.max_steps):
                from .envs.base import observation_to_batch

                batch = observation_to_batch(observation, config.data.proposal_dim, device)
                output = model.forward_step(batch, state)
                navigation_prompt = navigation_prompt or output.navigation_prompts[0]
                probabilities = output.logits.softmax(-1)[0]
                action = int(probabilities.argmax())
                transition = env.step(action)
                trace.append(
                    {
                        "step": time,
                        "action": config.data.actions[action],
                        "probability": float(probabilities[action]),
                        "distance_before": observation.distance_to_goal,
                        "distance_after": transition.observation.distance_to_goal,
                        "selected_history": output.selected_history[0],
                        "structured_history_prompt": output.structured_prompts[0] or None,
                        "loc_frontier": output.loc_frontier_ids[0],
                        "loc_context": output.loc_contexts[0],
                    }
                )
                observation = transition.observation
                if transition.terminated or transition.truncated:
                    break
        document = {
            "episode_id": observation.episode_id,
            "instruction": observation.instruction,
            "navigation_prompt": navigation_prompt,
            "final_distance": observation.distance_to_goal,
            "trace": trace,
        }
        if args.output:
            destination = Path(args.output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        print(json.dumps(document, ensure_ascii=False, indent=2))
    finally:
        env.close()
        env_factory.close()
    return 0


def command_show_config(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.overrides)
    print(json.dumps(config.to_dict(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="s2d-uav")
    subparsers = parser.add_subparsers(dest="command", required=True)

    toy = subparsers.add_parser("make-toy-data", help="Generate deterministic smoke trajectories")
    _base_config_parser(toy)
    toy.add_argument("--output", required=True)
    toy.add_argument("--train-episodes", type=int, default=12)
    toy.add_argument("--val-episodes", type=int, default=4)
    toy.set_defaults(handler=command_make_toy_data)

    normalize = subparsers.add_parser(
        "normalize-data", help="Normalize a dataset to the JSONL contract"
    )
    normalize.add_argument("--input", required=True)
    normalize.add_argument("--output", required=True)
    normalize.add_argument(
        "--format", choices=["generic", "aerialvln", "openfly"], default="generic"
    )
    normalize.set_defaults(handler=command_normalize)

    train_bc = subparsers.add_parser("train-bc", help="Stage 1 behavior-cloning training")
    _base_config_parser(train_bc)
    train_bc.set_defaults(handler=command_train_bc)

    train_grpo = subparsers.add_parser("train-grpo", help="Stage 2 grouped policy optimization")
    _base_config_parser(train_grpo)
    train_grpo.add_argument("--bc-checkpoint", required=True)
    train_grpo.add_argument("--env-factory")
    train_grpo.add_argument("--groups-per-epoch", type=int, default=100)
    train_grpo.add_argument("--reward-encoder", choices=["auto", "clip", "shared"], default="auto")
    train_grpo.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    train_grpo.set_defaults(handler=command_train_grpo)

    evaluate = subparsers.add_parser("evaluate", help="Run online NE/SR/OSR evaluation")
    _base_config_parser(evaluate)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--env-factory")
    evaluate.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="episode count (defaults to 240 for complete OpenFly, otherwise 100)",
    )
    evaluate.add_argument("--output")
    evaluate.add_argument("--rgb-noise-sigma", type=float, default=0.0)
    evaluate.add_argument("--noise-seed", type=int, default=42)
    evaluate.set_defaults(handler=command_evaluate)

    infer = subparsers.add_parser(
        "infer", help="Run one deterministic episode with a detailed trace"
    )
    _base_config_parser(infer)
    infer.add_argument("--checkpoint", required=True)
    infer.add_argument("--env-factory")
    infer.add_argument("--episode-id")
    infer.add_argument("--output")
    infer.set_defaults(handler=command_infer)

    aggregate = subparsers.add_parser(
        "aggregate-seeds", help="Compute sample mean and standard deviation across seed metrics"
    )
    aggregate.add_argument("--inputs", nargs="+", required=True)
    aggregate.add_argument("--output")
    aggregate.set_defaults(handler=command_aggregate_seeds)

    profile = subparsers.add_parser("profile", help="Profile one-pass policy inference")
    _base_config_parser(profile)
    profile.add_argument("--checkpoint")
    profile.add_argument("--env-factory")
    profile.add_argument("--warmup", type=int, default=10)
    profile.add_argument("--iterations", type=int, default=100)
    profile.add_argument("--output")
    profile.set_defaults(handler=command_profile)

    show = subparsers.add_parser("show-config", help="Validate and print a resolved configuration")
    _base_config_parser(show)
    show.set_defaults(handler=command_show_config)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        if "--debug" in (argv or sys.argv[1:]):
            raise
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
