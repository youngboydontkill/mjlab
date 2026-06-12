# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MjLab is a MuJoCo-based reinforcement learning framework for legged robotics. It uses GPU-accelerated simulation via MuJoCo Warp (NVIDIA Warp) and integrates with RSL-RL for PPO training. The framework supports quadruped (Unitree Go1) and humanoid (G1, Kuavo S54) robots.

## Running Commands

### Training
```bash
python -m mjlab.scripts.train <TASK_ID> [OPTIONS]
# Examples:
python -m mjlab.scripts.train Mjlab-Velocity-Rough-Unitree-Go1
python -m mjlab.scripts.train Mjlab-Velocity-Rough-Kuavo-S54 --gpu-ids 0 --video
```

### Playing / Evaluation
```bash
python -m mjlab.scripts.play <TASK_ID> [OPTIONS]
# Examples:
python -m mjlab.scripts.play Mjlab-Velocity-Rough-Unitree-Go1 --wandb-run-path <path>
python -m mjlab.scripts.play Mjlab-Velocity-Rough-Unitree-Go1 --agent zero  # zero-action policy
python -m mjlab.scripts.play Mjlab-Velocity-Rough-Unitree-Go1 --agent random --viewer viser  # web viewer
```

### Other CLI Tools
```bash
python -m mjlab.scripts.list_envs          # List all registered tasks
python -m mjlab.scripts.demo <TASK_ID>     # Demo mode with dummy agent
python -m mjlab.scripts.visualize_terrain  # Visualize terrain config
python -m mjlab.scripts.nan_viz            # Visualize NaN guard output
python -m mjlab.scripts.export_scene       # Export MuJoCo scene XML
python -m mjlab.scripts.csv_to_npz         # Convert CSV motion to NPZ
```

### Multi-GPU Training
Multi-GPU uses torchrunx. Specify `--gpu-ids all` or `--gpu-ids 0 1 2` to use multiple GPUs.

## Architecture

### Manager-Based Environment Design

The core environment (`ManagerBasedRlEnv` in `envs/manager_based_rl_env.py`) delegates to nine managers, each handling one aspect:

| Manager | Config Type | Purpose |
|---------|-------------|---------|
| `ActionManager` | `ActionTermCfg` | Execute actions (joint position/velocity) |
| `ObservationManager` | `ObservationTermCfg` / `ObservationGroupCfg` | Compute observations with noise/corruption |
| `RewardManager` | `RewardTermCfg` | Compute weighted reward terms |
| `TerminationManager` | `TerminationTermCfg` | Check episode termination |
| `CommandManager` | `CommandTermCfg` | Generate commands (velocity targets, motions) |
| `EventManager` | `EventTermCfg` | Domain randomization (reset/startup/interval modes) |
| `CurriculumManager` | `CurriculumTermCfg` | Adjust task difficulty over training |
| `MetricsManager` | `MetricsTermCfg` | Log custom metrics |
| `RecorderManager` | `RecorderTermCfg` | Record rollout data |

Each term config references a function or class. Class-based terms are instantiated with `(cfg, env)` for stateful computation.

### Task Registration System

Tasks are registered via `register_mjlab_task()` in `tasks/registry.py`. Each robot config package (e.g., `tasks/velocity/config/go1/__init__.py`) calls this at import time with a `task_id`, env config, play config, RL config, and optional runner class.

The `tasks/__init__.py` auto-discovers all subpackages (excluding `utils` and `.mdp`) using `import_packages()`, which triggers registration. The `__init__.py` at the package root also loads external task packages registered via the `mjlab.tasks` entry point group.

Registered task IDs follow the pattern: `Mjlab-{TaskType}-{Terrain}-{Robot}`, e.g., `Mjlab-Velocity-Rough-Unitree-Go1`.

### Task Configuration Pattern

Tasks use a **factory pattern**: `tasks/velocity/velocity_env_cfg.py` provides `make_velocity_env_cfg()` returning a base `ManagerBasedRlEnvCfg`. Robot-specific configs (in `tasks/velocity/config/{robot}/env_cfgs.py`) call this factory and override robot-specific fields marked with `# Set per-robot` comments.

Key configuration hierarchy:
- `ManagerBasedRlEnvCfg` — top-level env config (scene, obs, actions, rewards, terminations, commands, events, curriculum, metrics, sim params)
- `SceneCfg` — entity, terrain, sensors, num_envs
- `SimulationCfg` — MuJoCo physics params (timestep, iterations), NaN guard, CUDA graph settings
- `RslRlOnPolicyRunnerCfg` — PPO hyperparams, actor/critic network architecture, logging

### CLI Argument Parsing

Uses `tyro` for type-safe CLI parsing from frozen dataclasses. Two-stage parsing: first select task ID from registered tasks, then parse task-specific overrides. Supports nested config overrides via dot notation: `--env.sim.mujoco.timestep 0.002`. Tyro flags are configured in `__init__.py` as `TYRO_FLAGS`.

### Simulation Layer

`sim/` wraps MuJoCo with GPU acceleration via `mujoco_warp`. Supports CUDA graph capture for reduced kernel launch overhead. The variant system enables per-environment mesh differences and domain randomization by expanding model fields.

### Sensor System

Sensors (`sensor/`) include: `ContactSensor`, `RayCastSensor` (terrain scanning), `TerrainHeightSensor` (per-point height queries), `CameraSensor` (RGB), and `BuiltinSensor` (IMU, force). GPU-accelerated with shared render contexts.

### Domain Randomization

`envs/mdp/dr/` provides DR functions for: body (mass, COM, inertia), joint (friction, damping, armature), geom (size, position), material (friction, restitution), site, actuator, light, camera, pair, and tendon properties.

### Asset Zoo

Robot configurations in `asset_zoo/robots/` each provide: MJCF XML path, spec factory, actuator config, initial state, collision config, and action scale. Currently supports: Unitree Go1, Unitree G1, DeepRobotics Kuavo S54, I2RT YAM.

### Terrain System

`terrains/` generates procedural terrains using primitives (stairs, beams) and heightfields (Perlin noise, waves). Named presets in `terrains/config.py`: `ROUGH_TERRAINS_CFG`, `STAIRS_TERRAINS_CFG`, `ALL_TERRAINS_CFG`.

### RL Integration

`rl/` provides `MjlabOnPolicyRunner` (base runner with ONNX export) and `RslRlVecEnvWrapper`. Task-specific runners (e.g., `VelocityOnPolicyRunner`) extend the base. Config hierarchy: `RslRlBaseRunnerCfg` → `RslRlOnPolicyRunnerCfg` (adds actor/critic/algorithm configs).

### Viewers

Three viewer options: `NativeMujocoViewer` (MuJoCo native, requires display), `ViserPlayViewer` (web-based, supports checkpoint hot-swapping), `OffscreenRenderer` (headless, for video recording).

## Adding a New Robot to the Velocity Task

1. Add robot MJCF XML and config in `asset_zoo/robots/{robot_name}/`
2. Create `tasks/velocity/config/{robot_name}/env_cfgs.py` — call `make_velocity_env_cfg()` and override robot-specific fields (entity, sensors, viewer body, foot geoms, posture stds, reward weights)
3. Create `tasks/velocity/config/{robot_name}/rl_cfg.py` — define PPO runner config
4. Create `tasks/velocity/config/{robot_name}/__init__.py` — call `register_mjlab_task()` with the task ID, configs, and `VelocityOnPolicyRunner`

## Key Conventions

- All configs are frozen `@dataclass` instances parsed by `tyro`
- Functions referenced in term configs accept `(env, **params)` as signature
- `SceneEntityCfg` uses regex for body/joint/geom name matching (e.g., `".*_hip_joint"`)
- Environment variable `MJLAB_WARP_QUIET=1` suppresses Warp kernel compilation output
- Logging defaults to `logs/rsl_rl/{experiment_name}/{timestamp}_{run_name}/`
- WandB is the default logger; tensorboard is also supported via `--agent.logger tensorboard`
