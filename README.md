# UAV Obstacle Avoidance with Deep Reinforcement Learning

A PPO-based agent that learns to navigate a UAV through 3D environments with static and dynamic obstacles, using noisy range sensor observations.

## Overview

The project uses a **two-track strategy**:

- **Track A (Primary):** Custom lightweight Gymnasium environment with simplified 3D kinematics. Fast training with full control over observation, action, and reward design.
- **Track B (Validation):** [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) (PyBullet, Crazyflie 2.x dynamics) for physics-based validation of trained policies.

The agent receives 28-dimensional observations (position, velocity, relative goal, 16 range sensor readings, previous action) and outputs 3D velocity commands. Training uses curriculum learning to progressively increase sensor noise and obstacle difficulty.

## Project Structure

```
├── envs/
│   ├── uav_env.py           # Custom Gymnasium environment
│   ├── obstacles.py          # Obstacle generation (static + dynamic)
│   ├── sensors.py            # Range sensor simulation with noise models
│   └── dynamics.py           # UAV kinematic/dynamic model
├── training/
│   ├── train.py              # Main training script (PPO + SB3)
│   ├── callbacks.py          # Noise curriculum, reward logging, difficulty scaling
│   ├── hyperparams.yaml      # Hyperparameter configuration
│   ├── sweep.py              # Optuna hyperparameter sweep
│   └── train_multi_seed.py   # Multi-seed training for statistical rigor
├── evaluation/
│   ├── evaluate.py           # Deterministic evaluation with expanded metrics
│   ├── visualize.py          # 3D/2D trajectory plotting and animation
│   ├── noise_analysis.py     # Noise robustness sweep and plots
│   ├── learning_curves.py    # TensorBoard log parsing and plotting
│   └── report.py             # Auto-generated markdown results report
├── pybullet_validation/
│   ├── aviary.py             # Custom BaseAviary subclass (Track B)
│   ├── wrapper.py            # VecEnv wrapper for policy transfer
│   └── transfer.py           # Direct eval, fine-tuning, Track A vs B comparison
├── requirements.txt
└── CLAUDE.md                 # Development guidelines
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # Linux/macOS

pip install -r requirements.txt
```

**Track B (optional):** Requires MSVC C++ Build Tools on Windows for pybullet.
```bash
pip install pybullet
pip install git+https://github.com/utiasDSL/gym-pybullet-drones.git
```

## Usage

### Train

```bash
python training/train.py --config training/hyperparams.yaml
```

Use `--debug` for single-env DummyVecEnv mode. Use `--seed N` to override the config seed.

### Monitor Training

```bash
tensorboard --logdir results/logs
```

### Evaluate

```bash
python evaluation/evaluate.py \
    --model results/best_model/best_model.zip \
    --vec-normalize results/best_model/vec_normalize.pkl \
    --episodes 100 \
    --save-json
```

### Noise Robustness Analysis

```bash
# Sweep sensor noise levels
python evaluation/noise_analysis.py \
    --model results/best_model/best_model.zip \
    --vec-normalize results/models/vec_normalize.pkl \
    --sweep-type noise

# Also: --sweep-type dropout | bias | grid
```

### Visualize Trajectories

```bash
python evaluation/visualize.py \
    --trajectory results/trajectories.npy \
    --animate --output results/figures/trajectory.gif
```

### Hyperparameter Sweep

```bash
python training/sweep.py --n-trials 50 --timesteps 500000
```

### Multi-Seed Training

```bash
python training/train_multi_seed.py train --config training/hyperparams.yaml
python training/train_multi_seed.py aggregate --results-dir results
```

### Track B: PyBullet Validation

```bash
# Validate environment setup
python pybullet_validation/transfer.py check

# Direct policy transfer evaluation
python pybullet_validation/transfer.py evaluate \
    --model results/best_model/best_model.zip \
    --vec-normalize results/models/vec_normalize_5M.pkl

# Fine-tune in PyBullet
python pybullet_validation/transfer.py finetune \
    --model results/best_model/best_model.zip \
    --timesteps 500000

# Side-by-side Track A vs Track B comparison
python pybullet_validation/transfer.py compare \
    --model results/best_model/best_model.zip \
    --vec-normalize results/models/vec_normalize_5M.pkl
```

## Environment Details

| Property | Value |
|---|---|
| Observation | 28-dim continuous Box (pos, vel, rel_goal, 16 sensors, prev_action) |
| Action | Box(-1, 1, shape=(3,)) — velocity commands (vx, vy, vz) |
| Max velocity | 2.0 m/s |
| Episode length | 500 steps (25s at dt=0.05) |
| Goal threshold | 0.5 m |
| Collision radius | 0.25 m |

### Reward Function

| Component | Weight | Description |
|---|---|---|
| Goal progress | +10.0 | Positive change in distance to goal |
| Goal reached | +200.0 | Terminal bonus |
| Time efficiency | +50.0 | Bonus scaled by remaining steps |
| Step penalty | -0.1 | Per-step cost |
| Smoothness | -0.5 | Action change magnitude |
| Proximity | -1.0 | Exponential, velocity-aware obstacle penalty |
| Collision | -50.0 | Terminal penalty |

### Sensor Noise Curriculum

| Phase | Steps | Noise Std | Dropout | Bias Drift |
|---|---|---|---|---|
| 1 | 0 – 500K | 0.0 | 0% | 0.0 |
| 2 | 500K – 1M | 0.05 m | 0% | 0.0 |
| 3 | 1M – 2M | 0.1 m | 5% | 0.0 |
| 4 | 2M+ | 0.2 m | 10% | 0.002 |

### Difficulty Curriculum

| Phase | Steps | Static Obstacles | Dynamic Obstacles |
|---|---|---|---|
| 1 | 0 – 500K | 3 | 0 |
| 2 | 500K – 1.5M | 5 | 0 |
| 3 | 1.5M – 3M | 7 | 2 |
| 4 | 3M+ | 10 | 3 |

## Key Dependencies

- Python 3.10+
- stable-baselines3 2.x
- gymnasium 1.2+
- PyTorch 2.x
- numpy, matplotlib, tensorboard, optuna
- pybullet + gym-pybullet-drones (Track B, optional)
