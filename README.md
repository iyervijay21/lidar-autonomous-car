# LiDAR Autonomous Car

A small car that drives itself with a 3D LiDAR. A Vision Transformer finds
obstacles in voxelized point clouds, a planner turns the obstacle map into
a command, and an Arduino drives the motors.

```mermaid
flowchart LR
    L[LiDAR scan<br/>x, y, z, intensity] --> V[Voxelize<br/>100×100×20 · 0.1 m]
    V --> T[VoxelViT<br/>6 layers · 8 heads · 256-d]
    T --> M[Obstacle map<br/>10×10 cells of 1 m²<br/>free / car / pedestrian / cone]
    M --> P[Planner<br/>forward · left · right · stop]
    P --> S[Serial] --> A[Arduino + L298N<br/>500 ms watchdog]
    A -. next scan .-> L
```

## How it works

1. **Voxelize.** The 10 m × 10 m area in front of the car becomes a 100×100×20 grid
   of 0.1 m voxels with two features each: occupancy and mean intensity.
2. **Tokenize.** Each 10×10 column of voxels (1 m × 1 m on the ground, full height)
   becomes one token: 100 tokens per scan.
3. **Attend.** A 6-layer Transformer encoder (8 heads, 256-d, 5.8M parameters)
   lets every cell see the whole scene, then classifies each cell as free, car,
   pedestrian or cone.
4. **Plan.** The planner checks the corridor the car will sweep. It stops if an
   obstacle is within 1 m, steers toward the side with more free space if one is
   within 4 m, and otherwise drives forward with speed scaled by the clear distance.
5. **Act.** Commands like `F180\n` go over serial to the Arduino. If no command
   arrives for 500 ms, the firmware stops the motors.

## Results

Trained for 3,000 steps (AdamW, lr 3e-4 with one-cycle schedule, weight decay 1e-4,
batch 8) on synthetic scenes, evaluated on 200 held-out scenes
(`checkpoints/metrics.json`):

| Metric | Value |
| --- | --- |
| Obstacle precision | 99.6% |
| Obstacle recall | 99.4% |
| Obstacle F1 | 99.5% |
| Class accuracy on obstacle cells | 98.3% |
| Recall: car / pedestrian / cone | 99.7% / 96.5% / 86.5% |
| Inference, CPU (laptop) | ~10–50 ms per scan |

Cones are the hardest class: they are small and cover only a few voxels.

The scenes are synthetic (a noisy ground plane plus cars, pedestrians and cones
with class-typical sizes and reflectivity), so these numbers are an upper bound.
Real scans have occlusion, sparser far points and clutter; fine-tune on recorded
data before driving.

## Run it

```bash
pip install -e ".[dev]"
pytest -q
python -m lidarcar.train --steps 3000                  # ~10 min on a laptop CPU
python -m lidarcar.run --checkpoint checkpoints/voxelvit.pt --source synthetic
```

Drive the real car by recording scans as `.npy` files with columns
`x, y, z, intensity` (x forward, y left, z up, metres) and passing the Arduino's port:

```bash
pip install -e ".[hardware]"
python -m lidarcar.run --checkpoint checkpoints/voxelvit.pt --source scans/ --port /dev/ttyACM0
```

Flash `firmware/motor_controller/motor_controller.ino` to the Arduino first.

## Layout

| Path | What it is |
| --- | --- |
| `src/lidarcar/config.py` | Grid, model and training settings |
| `src/lidarcar/voxelize.py` | Point cloud → voxel grid |
| `src/lidarcar/synthetic.py` | Labelled synthetic scenes |
| `src/lidarcar/model.py` | VoxelViT |
| `src/lidarcar/train.py` | Training and evaluation |
| `src/lidarcar/planner.py` | Obstacle map → command |
| `src/lidarcar/bridge.py` | Serial link to the Arduino (dry run without a port) |
| `src/lidarcar/run.py` | The sense → think → act loop |
| `firmware/motor_controller/` | Arduino sketch for an L298N differential drive |

## License

MIT
