"""Train and evaluate VoxelViT on synthetic scenes.

    python -m lidarcar.train --steps 3000 --out checkpoints/voxelvit.pt
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict

import numpy as np
import torch
from torch import nn

from .config import CLASSES, ModelConfig, TrainConfig, VoxelConfig
from .model import VoxelViT
from .synthetic import make_scene
from .voxelize import voxelize


def batch(rng: np.random.Generator, n: int, vcfg: VoxelConfig, mcfg: ModelConfig) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for _ in range(n):
        points, labels, _ = make_scene(rng, vcfg, mcfg)
        xs.append(voxelize(points, vcfg))
        ys.append(labels)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def class_weights(mcfg: ModelConfig) -> torch.Tensor:
    # obstacles cover few cells; weight them up so the model doesn't just predict "free"
    return torch.tensor([1.0] + [4.0] * (mcfg.num_classes - 1))


@torch.no_grad()
def evaluate(model: VoxelViT, scenes: int, seed: int, vcfg: VoxelConfig, mcfg: ModelConfig) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    tp = fp = fn = correct = total = 0
    per_class_correct = np.zeros(mcfg.num_classes)
    per_class_total = np.zeros(mcfg.num_classes)
    for start in range(0, scenes, 16):
        x, y = batch(rng, min(16, scenes - start), vcfg, mcfg)
        pred = model(x).argmax(-1)
        correct += (pred == y).sum().item()
        total += y.numel()
        obstacle_pred, obstacle_true = pred > 0, y > 0
        tp += (obstacle_pred & obstacle_true).sum().item()
        fp += (obstacle_pred & ~obstacle_true).sum().item()
        fn += (~obstacle_pred & obstacle_true).sum().item()
        for c in range(mcfg.num_classes):
            mask = y == c
            per_class_total[c] += mask.sum().item()
            per_class_correct[c] += (pred[mask] == c).sum().item()
    model.train()
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    obstacle_cells = per_class_total[1:].sum()
    return {
        "cell_accuracy": correct / max(1, total),
        "obstacle_precision": precision,
        "obstacle_recall": recall,
        "obstacle_f1": 2 * precision * recall / max(1e-9, precision + recall),
        "obstacle_class_accuracy": float(per_class_correct[1:].sum() / max(1, obstacle_cells)),
        **{f"recall_{CLASSES[c]}": float(per_class_correct[c] / max(1, per_class_total[c])) for c in range(mcfg.num_classes)},
    }


def train(tcfg: TrainConfig = TrainConfig(), mcfg: ModelConfig = ModelConfig(), vcfg: VoxelConfig = VoxelConfig(),
          log_every: int = 100, verbose: bool = True) -> tuple[VoxelViT, list[float]]:
    torch.manual_seed(tcfg.seed)
    rng = np.random.default_rng(tcfg.seed)
    model = VoxelViT(mcfg, vcfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=tcfg.lr, total_steps=tcfg.steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(mcfg))
    losses = []
    start = time.time()
    for step in range(1, tcfg.steps + 1):
        x, y = batch(rng, tcfg.batch_size, vcfg, mcfg)
        loss = loss_fn(model(x).reshape(-1, mcfg.num_classes), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        if verbose and step % log_every == 0:
            print(f"step {step:5d}  loss {np.mean(losses[-log_every:]):.4f}  {time.time() - start:.0f}s", flush=True)
    return model, losses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=TrainConfig.steps)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--out", default="checkpoints/voxelvit.pt")
    parser.add_argument("--metrics", default="checkpoints/metrics.json")
    args = parser.parse_args()
    tcfg = TrainConfig(steps=args.steps, lr=args.lr)
    model, _ = train(tcfg)
    metrics = evaluate(model, tcfg.eval_scenes, seed=10_000, vcfg=VoxelConfig(), mcfg=ModelConfig())
    from pathlib import Path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "model_config": asdict(ModelConfig())}, args.out)
    Path(args.metrics).write_text(json.dumps(metrics | {"train_config": asdict(tcfg)}, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
