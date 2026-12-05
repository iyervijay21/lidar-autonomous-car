"""Turns the obstacle map into a driving command.

The map is (cells_x, cells_y): x = metres ahead, y = lateral cells from right
(-5 m) to left (+5 m). The car is 1 m wide and sits at the middle of the y axis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Command:
    action: str  # FORWARD | LEFT | RIGHT | STOP
    speed: int   # 0..255 PWM
    reason: str


@dataclass(frozen=True)
class PlannerConfig:
    corridor_half_width: int = 1   # cells either side of centre that the car sweeps
    stop_distance: int = 1         # cells (metres): obstacle this close -> stop
    avoid_distance: int = 4        # cells: obstacle within this -> steer around
    lookahead: int = 6             # cells used to compare left vs right
    max_speed: int = 200
    min_speed: int = 90


def plan(obstacles: np.ndarray, cfg: PlannerConfig = PlannerConfig()) -> Command:
    """obstacles: boolean or class array; anything > 0 counts as blocked."""
    blocked = np.asarray(obstacles) > 0
    cells_x, cells_y = blocked.shape
    mid = cells_y // 2
    lo, hi = mid - cfg.corridor_half_width, mid + cfg.corridor_half_width
    corridor = blocked[:, lo:hi]
    hits = np.nonzero(corridor.any(axis=1))[0]
    nearest = int(hits[0]) if len(hits) else cells_x

    if nearest < cfg.stop_distance:
        return Command("STOP", 0, f"obstacle {nearest} m ahead")
    if nearest >= cfg.avoid_distance:
        speed = int(cfg.min_speed + (cfg.max_speed - cfg.min_speed) * min(1.0, nearest / cells_x))
        return Command("FORWARD", speed, f"path clear for {nearest} m")

    near = blocked[: cfg.lookahead]
    right_free = (~near[:, :lo]).sum()   # low y = right side
    left_free = (~near[:, hi:]).sum()
    side_clear = lambda cols: not blocked[: cfg.stop_distance + 1, cols].any()  # noqa: E731
    left_ok = side_clear(slice(hi, min(cells_y, hi + 2)))
    right_ok = side_clear(slice(max(0, lo - 2), lo))
    if not (left_ok or right_ok):
        return Command("STOP", 0, f"obstacle {nearest} m ahead, both sides blocked")
    go_left = left_ok and (left_free >= right_free or not right_ok)
    return Command("LEFT" if go_left else "RIGHT", cfg.min_speed,
                   f"obstacle {nearest} m ahead, more space on the {'left' if go_left else 'right'}")
