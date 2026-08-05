#!/usr/bin/env python3
"""Run the official AirVLN environment behind a trusted-localhost RPC boundary.

This file intentionally imports no s2d_uav modules so it can run in AirVLN's original
Python environment.  multiprocessing.connection uses authenticated pickle transport;
never expose this listener to an untrusted network.
"""

from __future__ import annotations

import argparse
import copy
import os
import random
import sys
import traceback
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-root", required=True)
    parser.add_argument("--split", choices=["val_seen", "val_unseen", "test"], default="val_unseen")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=39001)
    parser.add_argument("--authkey", default="s2d-aerialvln")
    parser.add_argument("--simulator-tool-port", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--depthvis-policy",
        choices=["invalid", "normalized"],
        default="invalid",
        help="Scenes 1/7 expose DepthVis, not metric depth; invalid is scientifically safe.",
    )
    return parser.parse_args()


def initialize_official_environment(options: argparse.Namespace):
    root = Path(options.official_root).resolve()
    if not (root / "src" / "vlnce_src" / "env.py").is_file():
        raise FileNotFoundError(f"Not an AirVLN checkout: {root}")
    os.chdir(root / "src")
    sys.path.insert(0, str(root))
    random.seed(options.seed)
    np.random.seed(options.seed % (2**32 - 1))
    sys.argv = [
        "aerialvln_sidecar",
        "--project_prefix",
        str(root),
        "--run_type",
        "eval",
        "--collect_type",
        "TF",
        "--batchSize",
        "1",
        "--maxAction",
        "500",
        "--EVAL_DATASET",
        options.split,
        "--simulator_tool_port",
        str(options.simulator_tool_port),
    ]
    from src.common.param import args
    from src.vlnce_src.env import AirVLNENV
    from src.vlnce_src.util import Tokenizer, read_vocab

    vocabulary = read_vocab(args.TRAIN_VOCAB)
    tokenizer = Tokenizer(vocab=vocabulary, encoding_length=args.maxInput)
    environment = AirVLNENV(
        batch_size=1,
        split=options.split,
        seed=1,
        tokenizer=tokenizer,
        dataset_group_by_scene=True,
    )
    return environment


class Server:
    def __init__(self, environment, depthvis_policy: str) -> None:
        self.environment = environment
        self.depthvis_policy = depthvis_policy
        self.records = list(environment.data)
        self.cursor = 0
        self.last_action = None

    def _select(self, episode_id, seed):
        if episode_id is not None:
            for record in self.records:
                if str(record.get("episode_id")) == str(episode_id):
                    return record
            raise KeyError(f"Unknown AerialVLN episode_id: {episode_id}")
        if not self.records:
            raise RuntimeError("AerialVLN split is empty")
        if seed is not None:
            random.seed(int(seed))
            np.random.seed(int(seed) % (2**32 - 1))
        record = self.records[self.cursor % len(self.records)]
        self.cursor += 1
        return record

    def _payload(self, result):
        observation, _, done, info = result[0]
        state = self.environment.sim_states[0]
        item = self.environment.batch[0]
        rgb = np.asarray(observation["rgb"])
        depth = np.asarray(observation["depth"], dtype=np.float32)
        scene_id = int(item["scene_id"])
        depth_is_metric = scene_id not in {1, 7}
        if depth_is_metric:
            depth = depth * 100.0
        elif self.depthvis_policy == "invalid":
            depth = np.full(depth.shape, np.nan, dtype=np.float32)
        # AirSim's helper returns pitch, roll, yaw for this quaternion.
        import airsim

        yaw = float(airsim.to_eularian_angles(state.pose.orientation)[2])
        instruction = item["instruction"]["instruction_text"]
        official_metrics = {
            key: None if info.get(key) is None else float(info[key])
            for key in (
                "distance_to_goal",
                "success",
                "oracle_success",
                "ndtw",
                "sdtw",
                "path_length",
                "steps_taken",
            )
        }
        payload = {
            "rgb": rgb,
            "depth": depth,
            "depth_is_metric": depth_is_metric,
            "pose": [
                state.pose.position.x_val,
                state.pose.position.y_val,
                state.pose.position.z_val,
                yaw,
            ],
            "instruction": instruction,
            "episode_id": str(item["episode_id"]),
            "split": self.environment.split,
            # This value is the official horizontal XY metric from AirVLN env.py.
            "distance_to_goal": float(info["distance_to_goal"]),
        }
        collision = bool(info.get("is_collisioned", False))
        stopped = self.last_action == 0 and bool(info.get("done", done))
        terminated = bool(info.get("done", done))
        reason = "collision" if collision else "stop" if stopped else "horizon" if terminated else None
        return {
            "observation": payload,
            "terminated": terminated,
            "truncated": False,
            "info": {
                "stopped": stopped,
                "collision": collision,
                "termination_reason": reason,
                "official_metrics": official_metrics,
            },
        }

    def reset(self, request):
        record = self._select(request.get("episode_id"), request.get("seed"))
        self.environment.batch = [copy.deepcopy(record)]
        self.environment.VectorEnvUtil.set_batch(self.environment.batch)
        self.last_action = None
        return self._payload(self.environment.reset())

    def step(self, request):
        action = int(request["action"])
        if not 0 <= action < 8:
            raise ValueError(f"Invalid AerialVLN action id: {action}")
        self.last_action = action
        self.environment.makeActions([action])
        state = self.environment.sim_states[0]
        if state.step >= 500 and not state.is_end:
            state.is_end = True
            self.environment.update_measurements()
        return self._payload(self.environment.get_obs())

    def close(self):
        try:
            self.environment.delete_VectorEnvUtil()
        finally:
            simulator = getattr(self.environment, "simulator_tool", None)
            close = getattr(simulator, "_closeConnection", None)
            if callable(close):
                close()


def serve(options: argparse.Namespace) -> None:
    environment = initialize_official_environment(options)
    server = Server(environment, options.depthvis_policy)
    listener = Listener((options.host, options.port), authkey=options.authkey.encode())
    print(f"AerialVLN sidecar listening on {options.host}:{options.port}", flush=True)
    try:
        while True:
            connection = listener.accept()
            try:
                while True:
                    try:
                        request = connection.recv()
                    except EOFError:
                        break
                    command = request.get("command")
                    if command == "disconnect":
                        break
                    if command == "shutdown":
                        connection.send({"ok": True})
                        return
                    try:
                        response = server.reset(request) if command == "reset" else server.step(request) if command == "step" else None
                        if response is None:
                            raise ValueError(f"Unknown command: {command}")
                    except Exception:
                        response = {"error": traceback.format_exc()}
                    connection.send(response)
            finally:
                connection.close()
    finally:
        listener.close()
        server.close()


if __name__ == "__main__":
    serve(parse_args())
