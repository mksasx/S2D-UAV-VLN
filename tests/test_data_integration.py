from __future__ import annotations

import json
import shutil
from pathlib import Path

from torch.utils.data import DataLoader

from s2d_uav.config import load_config
from s2d_uav.data.dataset import VLNTrajectoryDataset, collate_trajectories
from s2d_uav.data.toy import generate_toy_dataset


def test_generated_dataset_round_trip(tmp_path) -> None:
    config = load_config("configs/smoke.yaml", ["training.max_rollout_steps=8"])
    counts = generate_toy_dataset(tmp_path, config, train_episodes=2, val_episodes=1)
    assert counts == {"train": 2, "val": 1}
    dataset = VLNTrajectoryDataset(tmp_path / "train.jsonl", config.data)
    batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=collate_trajectories)))
    assert batch.batch_size == 2
    assert batch.valid_steps.any()
    assert batch.proposal_features.shape[-1] == config.data.proposal_dim


def test_generated_manifest_is_portable_after_dataset_move(tmp_path) -> None:
    config = load_config("configs/smoke.yaml", ["training.max_rollout_steps=2"])
    original = tmp_path / "original"
    generate_toy_dataset(original, config, train_episodes=1, val_episodes=1)

    with (original / "train.jsonl").open(encoding="utf-8") as handle:
        record = json.loads(next(handle))
    for step in record["steps"]:
        assert not Path(step["rgb"]).is_absolute()
        assert not Path(step["depth"]).is_absolute()

    relocated = tmp_path / "relocated"
    shutil.copytree(original, relocated)
    shutil.rmtree(original)
    config.data.root = str(tmp_path / "unrelated-data-root")

    dataset = VLNTrajectoryDataset(relocated / "train.jsonl", config.data)
    sample = dataset[0]
    assert sample["steps"][0]["rgb"].shape == (3, *config.data.image_size)
    assert sample["steps"][0]["depth"].shape == (1, *config.data.image_size)
