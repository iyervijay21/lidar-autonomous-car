"""Sense -> think -> act loop.

    python -m lidarcar.run --checkpoint checkpoints/voxelvit.pt --source synthetic
    python -m lidarcar.run --checkpoint ... --source scans/ --port /dev/ttyACM0

`--source` is "synthetic" or a folder of .npy scans with (N, 4) x, y, z, intensity.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from .bridge import MotorBridge
from .config import CLASSES, ModelConfig
from .model import VoxelViT
from .planner import plan
from .synthetic import make_scene
from .voxelize import voxelize


def scans(source: str, seed: int = 0) -> Iterator[np.ndarray]:
    if source == "synthetic":
        rng = np.random.default_rng(seed)
        while True:
            yield make_scene(rng)[0]
    for path in sorted(Path(source).glob("*.npy")):
        yield np.load(path).astype(np.float32)


def load_model(checkpoint: str) -> VoxelViT:
    state = torch.load(checkpoint, map_location="cpu")
    model = VoxelViT(ModelConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    return model.eval()


@torch.no_grad()
def perceive(model: VoxelViT, points: np.ndarray) -> np.ndarray:
    voxels = torch.from_numpy(voxelize(points)).unsqueeze(0)
    return model(voxels).argmax(-1)[0].numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source", default="synthetic")
    parser.add_argument("--port", default=None, help="serial port of the Arduino; omit for a dry run")
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--hz", type=float, default=10.0)
    args = parser.parse_args()

    model, bridge = load_model(args.checkpoint), MotorBridge(args.port)
    try:
        for i, points in zip(range(args.frames), scans(args.source)):
            t0 = time.perf_counter()
            classes = perceive(model, points)
            command = plan(classes)
            bridge.send(command)
            seen = {CLASSES[c]: int((classes == c).sum()) for c in range(1, len(CLASSES)) if (classes == c).any()}
            print(f"frame {i:3d}  {command.action:7s} {command.speed:3d}  {command.reason:45s}  "
                  f"cells {seen}  {1000 * (time.perf_counter() - t0):.0f} ms")
            time.sleep(max(0.0, 1 / args.hz - (time.perf_counter() - t0)))
    finally:
        bridge.stop()


if __name__ == "__main__":
    main()
