"""Point cloud -> voxel grid the transformer can tokenize."""
from __future__ import annotations

import numpy as np

from .config import VoxelConfig


def voxelize(points: np.ndarray, cfg: VoxelConfig = VoxelConfig()) -> np.ndarray:
    """points: (N, 4) array of x, y, z, intensity (0..1).

    Returns a float32 array (2, Z, X, Y): channel 0 = occupancy (0/1),
    channel 1 = mean intensity of the points in each voxel.
    """
    gx, gy, gz = cfg.grid
    grid = np.zeros((2, gz, gx, gy), dtype=np.float32)
    if len(points) == 0:
        return grid
    mins = np.array([cfg.x_range[0], cfg.y_range[0], cfg.z_range[0]], dtype=np.float32)
    idx = np.floor((points[:, :3] - mins) / cfg.voxel_size).astype(np.int64)
    inside = (idx[:, 0] >= 0) & (idx[:, 0] < gx) & (idx[:, 1] >= 0) & (idx[:, 1] < gy) & (idx[:, 2] >= 0) & (idx[:, 2] < gz)
    idx, intensity = idx[inside], points[inside, 3]
    counts = np.zeros((gz, gx, gy), dtype=np.float32)
    sums = np.zeros((gz, gx, gy), dtype=np.float32)
    np.add.at(counts, (idx[:, 2], idx[:, 0], idx[:, 1]), 1.0)
    np.add.at(sums, (idx[:, 2], idx[:, 0], idx[:, 1]), intensity)
    occupied = counts > 0
    grid[0][occupied] = 1.0
    grid[1][occupied] = sums[occupied] / counts[occupied]
    return grid


def normalize_points(points: np.ndarray, sensor_height: float = 0.0) -> np.ndarray:
    """Shift z so the ground sits near 0 and clip intensity to 0..1."""
    out = points.astype(np.float32, copy=True)
    out[:, 2] -= sensor_height
    out[:, 3] = np.clip(out[:, 3], 0.0, 1.0)
    return out
