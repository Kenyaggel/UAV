# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Summary

UAV obstacle avoidance using Deep Reinforcement Learning. A PPO agent (Stable-Baselines3) learns to navigate a UAV through 3D environments with static and dynamic obstacles, using a custom Gymnasium environment with sensor noise modeling.

## Two-Track Strategy

- **Track A (Primary):** Custom lightweight Gymnasium environment with simplified 3D kinematics — fast training, full control over observation/action/reward design.
- **Track B (Validation):** gym-pybullet-drones (PyBullet, Crazyflie 2.x dynamics) for physics-based validation of trained policies.

## Target Code Structure

```
uav-obstacle-avoidance/
├── envs/
│   ├── uav_env.py          # Custom Gymnasium env (subclass gymnasium.Env)
│   ├── obstacles.py         # Obstacle generation and management
│   ├── sensors.py           # Range sensor simulation with noise models
│   └── dynamics.py          # UAV kinematic/dynamic model
├── training/
│   ├── train.py             # Main training script (PPO + SB3)
│   ├── callbacks.py         # Custom callbacks (eval, logging, curriculum)
│   └── hyperparams.yaml     # Hyperparameter configuration
├── evaluation/
│   ├── evaluate.py          # Deterministic evaluation over N episodes
│   ├── visualize.py         # Trajectory plotting and animation
│   └── noise_analysis.py    # Noise level sweep and robustness plots
├── pybullet_validation/
│   ├── aviary.py            # Custom aviary subclass for gym-pybullet-drones
│   └── transfer.py          # Policy transfer and retraining
├── configs/                 # Environment and training config files
├── results/                 # Saved models, logs, figures (gitignored)
└── requirements.txt
```

## Key Technical Decisions

### Environment Design
- **Observation space** (~28-dim continuous Box): UAV position (3), velocity (3), relative target position (3), range sensor readings (N≈16, with noise), previous action (3). All normalized to [-1, 1].
- **Action space**: Box(-1, 1, shape=(3,)) — velocity commands (vx, vy, vz), scaled to max 2 m/s.
- **Reward function** (multi-component): goal progress, collision penalty (-100), proximity warning (inverse distance), goal bonus (+200), step penalty (-0.1), action smoothness penalty. Monitor each component separately in TensorBoard.

### Sensor Noise (Curriculum)
Phase 1 (0–500K steps): no noise → Phase 2 (500K–1M): σ=0.05m → Phase 3 (1M–2M): σ=0.1m + 5% dropout → Phase 4 (2M+): σ=0.2m + 10% dropout + bias drift. Alternative: domain randomization (sample noise params per episode).

### PPO Hyperparameters (Starting Point)
- Policy: MlpPolicy [256, 256], lr=3e-4 (linear decay to 1e-5)
- n_steps=2048, batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip=0.2
- Entropy coeff: 0.01 → 0.001, total timesteps: 5M–10M
- Use SubprocVecEnv (8 envs) for training, DummyVecEnv for debugging
- Always wrap with VecNormalize; save normalization stats alongside model

## Build & Run Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Validate custom environment
python -c "from stable_baselines3.common.env_checker import check_env; from envs.uav_env import UAVEnv; check_env(UAVEnv())"

# Train
python training/train.py

# Monitor training
tensorboard --logdir results/logs

# Evaluate trained model
python evaluation/evaluate.py --model results/best_model.zip --episodes 100 --deterministic

# Visualize trajectories
python evaluation/visualize.py --trajectory results/trajectory.npy

# Noise robustness analysis
python evaluation/noise_analysis.py --model results/best_model.zip
```

## Key Dependencies

Python 3.10+, stable-baselines3 2.x, gymnasium 0.29+, torch 2.x, numpy, matplotlib, tensorboard, pybullet, gym-pybullet-drones (Track B), pandas.

## Critical Pitfalls

- Always use `VecNormalize` and **save/load normalization stats** alongside the model — without them, loaded models receive un-normalized observations and fail silently.
- Use `deterministic=True` for evaluation; use `EvalCallback` (not training reward) to judge progress.
- Seed numpy, torch, and the environment for reproducibility.
- Start simple (2D → 3D, no noise → noise) to isolate issues.
- Watch for reward hacking (e.g., agent spinning in place to avoid collisions while ignoring goal).
