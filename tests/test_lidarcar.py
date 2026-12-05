import numpy as np
import pytest
import torch

from lidarcar.bridge import MotorBridge, encode
from lidarcar.config import CLASSES, ModelConfig, TrainConfig, VoxelConfig
from lidarcar.model import VoxelViT
from lidarcar.planner import Command, plan
from lidarcar.synthetic import make_scene
from lidarcar.train import evaluate, train
from lidarcar.voxelize import voxelize


def test_grid_matches_spec():
    assert VoxelConfig().grid == (100, 100, 20)


def test_voxelize_places_points_and_averages_intensity():
    pts = np.array([[0.05, -4.95, -0.45, 0.2], [0.06, -4.94, -0.44, 0.6], [9.95, 4.95, 1.45, 1.0],
                    [20.0, 0.0, 0.0, 1.0]], dtype=np.float32)  # last one is out of range
    grid = voxelize(pts)
    assert grid.shape == (2, 20, 100, 100)
    assert grid[0].sum() == 2
    assert grid[0, 0, 0, 0] == 1 and grid[1, 0, 0, 0] == pytest.approx(0.4)
    assert grid[0, 19, 99, 99] == 1


def test_synthetic_labels_match_obstacles():
    rng = np.random.default_rng(3)
    for _ in range(20):
        points, labels, obstacles = make_scene(rng)
        assert labels.shape == (10, 10) and points.shape[1] == 4
        present = {CLASSES[c] for c in np.unique(labels) if c > 0}
        assert present <= {o.cls for o in obstacles}
        if not obstacles:
            assert (labels == 0).all()


def test_model_tokenizes_to_one_token_per_square_metre():
    model = VoxelViT(ModelConfig(layers=1, embed_dim=32, heads=4))
    voxels = torch.zeros(2, 2, 20, 100, 100)
    assert model.tokenize(voxels).shape == (2, 100, 2 * 20 * 10 * 10)
    assert model(voxels).shape == (2, 10, 10, len(CLASSES))


def test_full_size_model_matches_documented_architecture():
    model = VoxelViT()
    assert len(model.encoder.layers) == 6
    assert model.encoder.layers[0].self_attn.num_heads == 8
    assert model.encoder.layers[0].self_attn.embed_dim == 256


def test_short_training_learns_something():
    mcfg = ModelConfig(layers=2, embed_dim=64, heads=4, dropout=0.0)
    model, losses = train(TrainConfig(steps=120, batch_size=8, lr=1e-3), mcfg, verbose=False)
    assert np.mean(losses[-20:]) < np.mean(losses[:20]) * 0.7
    metrics = evaluate(model, 32, seed=99, vcfg=VoxelConfig(), mcfg=mcfg)
    assert metrics["obstacle_recall"] > 0.5


def grid(*cells):
    g = np.zeros((10, 10), dtype=int)
    for x, y in cells:
        g[x, y] = 1
    return g


def test_planner_drives_forward_on_clear_road():
    assert plan(grid()).action == "FORWARD"


def test_planner_stops_for_obstacle_right_in_front():
    assert plan(grid((0, 5))).action == "STOP"


def test_planner_steers_to_the_freer_side():
    # obstacle 2 m ahead in the corridor, and more clutter on the left (high y) side
    assert plan(grid((2, 4), (2, 5), (3, 7), (3, 8), (4, 8))).action == "RIGHT"
    assert plan(grid((2, 4), (2, 5), (3, 1), (3, 2), (4, 1))).action == "LEFT"


def test_planner_stops_when_boxed_in():
    walls = [(x, y) for x in range(0, 2) for y in range(1, 9) if not (x == 0 and y in (4, 5))] + [(1, 4), (1, 5)]
    assert plan(grid(*walls)).action == "STOP"


def test_serial_protocol():
    assert encode(Command("FORWARD", 180, "")) == b"F180\n"
    assert encode(Command("LEFT", 90, "")) == b"L090\n"
    assert encode(Command("STOP", 999, "")) == b"S255\n"
    bridge = MotorBridge()
    bridge.stop()
    assert bridge.sent == [b"S000\n"]
