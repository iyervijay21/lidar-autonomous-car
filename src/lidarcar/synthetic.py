"""Synthetic LiDAR scenes with labelled obstacles, for training without a dataset.

Each scene is a noisy ground plane plus a few obstacles (cars, pedestrians,
traffic cones) sampled as point clouds with class-typical size and
reflectivity. Labels are per 1 m x 1 m cell: which class occupies it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CLASSES, ModelConfig, VoxelConfig

# (length, width, height) ranges in metres and an intensity range per class
SHAPES = {
    "car": ((3.6, 4.6), (1.6, 1.9), (1.3, 1.5), (0.35, 0.6)),
    "pedestrian": ((0.3, 0.5), (0.3, 0.6), (1.5, 1.9), (0.15, 0.3)),
    "cone": ((0.3, 0.4), (0.3, 0.4), (0.5, 0.75), (0.8, 1.0)),
}


@dataclass
class Obstacle:
    cls: str
    x: float
    y: float
    length: float
    width: float
    height: float


def _sample_box(rng: np.random.Generator, o: Obstacle, intensity: tuple[float, float], density: float) -> np.ndarray:
    n = max(20, int(density * (o.length * o.width + 2 * o.height * (o.length + o.width))))
    pts = np.column_stack([
        rng.uniform(o.x - o.length / 2, o.x + o.length / 2, n),
        rng.uniform(o.y - o.width / 2, o.y + o.width / 2, n),
        rng.uniform(0.0, o.height, n),
        rng.uniform(*intensity, n),
    ])
    if o.cls == "cone":  # taper: narrower towards the top
        shrink = 1 - pts[:, 2] / o.height * 0.8
        pts[:, 0] = o.x + (pts[:, 0] - o.x) * shrink
        pts[:, 1] = o.y + (pts[:, 1] - o.y) * shrink
    # LiDAR mostly sees the near face: drop most points on the far side
    far = pts[:, 0] > o.x + o.length * 0.1
    keep = ~far | (rng.random(n) < 0.25)
    return pts[keep]


def make_scene(rng: np.random.Generator, vcfg: VoxelConfig = VoxelConfig(), mcfg: ModelConfig = ModelConfig(),
               max_obstacles: int = 5) -> tuple[np.ndarray, np.ndarray, list[Obstacle]]:
    """Return (points (N,4), labels (cells_x, cells_y) int64, obstacles)."""
    gx, gy, _ = vcfg.grid
    cells_x, cells_y = gx // mcfg.patch, gy // mcfg.patch
    cell = vcfg.voxel_size * mcfg.patch

    ground_n = 6000
    ground = np.column_stack([
        rng.uniform(*vcfg.x_range, ground_n), rng.uniform(*vcfg.y_range, ground_n),
        rng.normal(0.0, 0.03, ground_n), rng.uniform(0.05, 0.2, ground_n),
    ])
    clouds = [ground]
    labels = np.zeros((cells_x, cells_y), dtype=np.int64)
    obstacles: list[Obstacle] = []
    for _ in range(rng.integers(0, max_obstacles + 1)):
        cls = rng.choice(list(SHAPES), p=[0.4, 0.35, 0.25])
        (l0, l1), (w0, w1), (h0, h1), inten = SHAPES[cls]
        o = Obstacle(cls, rng.uniform(1.0, vcfg.x_range[1] - 1.0), rng.uniform(vcfg.y_range[0] + 1, vcfg.y_range[1] - 1),
                     rng.uniform(l0, l1), rng.uniform(w0, w1), rng.uniform(h0, h1))
        obstacles.append(o)
        clouds.append(_sample_box(rng, o, inten, density=400))
        # label every cell the obstacle footprint overlaps
        xs = range(int((o.x - o.length / 2 - vcfg.x_range[0]) // cell), int((o.x + o.length / 2 - vcfg.x_range[0]) // cell) + 1)
        ys = range(int((o.y - o.width / 2 - vcfg.y_range[0]) // cell), int((o.y + o.width / 2 - vcfg.y_range[0]) // cell) + 1)
        for cx in xs:
            for cy in ys:
                if 0 <= cx < cells_x and 0 <= cy < cells_y:
                    labels[cx, cy] = max(labels[cx, cy], CLASSES.index(cls))
    points = np.concatenate(clouds).astype(np.float32)
    points[:, :3] += rng.normal(0.0, 0.01, (len(points), 3))  # sensor noise
    return points, labels, obstacles
