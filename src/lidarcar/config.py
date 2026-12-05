"""All tunable numbers in one place."""
from __future__ import annotations

from dataclasses import dataclass

CLASSES = ["free", "car", "pedestrian", "cone"]


@dataclass(frozen=True)
class VoxelConfig:
    """Area in front of the car, in metres. x points forward, y left, z up."""
    x_range: tuple[float, float] = (0.0, 10.0)
    y_range: tuple[float, float] = (-5.0, 5.0)
    z_range: tuple[float, float] = (-0.5, 1.5)
    voxel_size: float = 0.1  # 0.1 m cubes -> 100 x 100 x 20 grid

    @property
    def grid(self) -> tuple[int, int, int]:
        size = lambda r: round((r[1] - r[0]) / self.voxel_size)  # noqa: E731
        return size(self.x_range), size(self.y_range), size(self.z_range)


@dataclass(frozen=True)
class ModelConfig:
    patch: int = 10          # 10 x 10 voxel columns per token -> 1 m x 1 m cells
    embed_dim: int = 256
    heads: int = 8
    layers: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    in_features: int = 2     # occupancy + mean intensity per voxel
    num_classes: int = len(CLASSES)


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 8
    steps: int = 3000
    eval_scenes: int = 200
    seed: int = 0
