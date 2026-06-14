# mjlab
## 常用参数文件
1. 仿真地形配置（terrain）：
    调用接口：tasks/velocity/velocity_env_cfg.py：416
    ```bash
    scene=SceneCfg(
      terrain=TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=replace(ROUGH_TERRAINS_CFG),
        max_init_terrain_level=5,
      ),
      sensors=(terrain_scan, foot_height_scan),
      num_envs=1,
      extent=2.0,
    )
    ```
    参数设置：terrains/config.py
    ```bash
    ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    sub_terrains={
        "flat": flat(proportion=0.2),
        "pyramid_stairs": pyramid_stairs(proportion=0.2, step_height_range=(0.0, 0.1)),
        "pyramid_stairs_inv": pyramid_stairs_inv(
        proportion=0.2, step_height_range=(0.0, 0.1)
        ),
        "hf_pyramid_slope": hf_pyramid_slope(proportion=0.1, slope_range=(0.0, 1.0)),
        "hf_pyramid_slope_inv": hf_pyramid_slope_inv(
        proportion=0.1, slope_range=(0.0, 1.0)
        ),
        "random_rough": random_rough(proportion=0.1),
        "wave_terrain": wave_terrain(proportion=0.1),
    },
    add_lights=True,
    )
    ```
2. 机器人配置（robot）：
    调用接口：tasks/velocity/velocity_env_cfg.py：417
    ```bash





# Kuavo S54 任务迁移文档：Isaac Lab → MJLab

> 迁移时间：2026-06-11
> 源任务：`Legged-Isaac-Velocity-Rough-Kuavo-S54-v0` (Isaac Lab / Isaac Sim)
> 目标任务：`Mjlab-Velocity-Rough-Kuavo-S54` (MJLab / MuJoCo Warp)

---

## 1. 迁移概览

将 S54 双足人形机器人的速度跟踪任务从 Isaac Lab（PhysX 后端）迁移到 MJLab（MuJoCo Warp 后端）。

### 1.1 训练命令

```bash
# 训练（默认4096 envs）
python -m mjlab.scripts.train Mjlab-Velocity-Rough-Kuavo-S54 \
    --env.scene.num-envs 4096

# 从 checkpoint 恢复
python -m mjlab.scripts.train Mjlab-Velocity-Rough-Kuavo-S54 \
    --agent.load-run <run_dir> \
    --agent.load-checkpoint model_1000.pt

# 查看所有可配置参数
python -m mjlab.scripts.train Mjlab-Velocity-Rough-Kuavo-S54 --help
```

### 1.2 文件清单

所有文件位于 MJLab 安装目录下：
```
/home/hitcsc/miniconda3/envs/isaac_lab/lib/python3.11/site-packages/mjlab/
```

| 文件 | 操作 | 说明 |
|------|------|------|
| `asset_zoo/robots/kuavo_s54/__init__.py` | 新建 | 包导出 |
| `asset_zoo/robots/kuavo_s54/s54_constants.py` | 新建 | 执行器/碰撞/关键帧/动作缩放 |
| `asset_zoo/robots/kuavo_s54/xmls/s54.xml` | 新建 | MuJoCo MJCF 物理模型 |
| `asset_zoo/robots/kuavo_s54/xmls/assets/*.STL` | 复制 | 47个网格文件（排除2f85夹爪） |
| `asset_zoo/robots/__init__.py` | 修改 | 添加 S54 导入 |
| `tasks/velocity/config/kuavo_s54/__init__.py` | 新建 | 任务注册 |
| `tasks/velocity/config/kuavo_s54/env_cfgs.py` | 新建 | 环境配置 |
| `tasks/velocity/config/kuavo_s54/rl_cfg.py` | 新建 | PPO 超参 |

---

## 2. 配置架构

MJLab 配置采用 **两层结构**：基础工厂函数 + 机器人特化覆盖。

```
velocity_env_cfg.py (基础工厂，所有 velocity 任务共享)
        │
        │  make_velocity_env_cfg()
        ▼
env_cfgs.py (S54 覆盖层)
        │
        │  kuavo_s54_rough_env_cfg()
        ▼
    __init__.py (注册到 MJLab task registry)
```

### 2.1 IsaacLab → MJLab 配置对应关系

```
IsaacLab                                            MJLab
─────────────────────────────────────────────────────────────────
ext_template/assets/kuavo.py                    →   s54_constants.py
    KuavoS54ArticulationCfg                         EntityCfg + BuiltinPositionActuatorCfg
    LejuDelayedPDActuatorCfg                        (位置控制，PD增益直接配置)

biped_s52/xml/biped_s52.xml                     →   kuavo_s54/xmls/s54.xml
    <motor> 执行器                                   移除（由 Python 定义）
    夹爪 body/tendon/equality                        移除（运动不需要）
    头部关节 <joint>                                  移除（固定到腰部）
    BodyVel/BodyGyro 传感器名                        → imu_lin_vel/imu_ang_vel

rough_env_cfg.py                                →   env_cfgs.py
    ObservationsCfg.PolicyCfg                        observations["actor"].terms
    ObservationsCfg.PrivilegedCfg                    observations["critic"].terms
    RewardsCfg / TerminationsCfg                     rewards / terminations

rsl_rl_ppo_cfg.py                               →   rl_cfg.py
    RslRlPpoActorCriticCfg                          RslRlOnPolicyRunnerCfg
```

---

## 3. 机器人配置 (s54_constants.py)

### 3.1 执行器分组

| 执行器组 | 关节 | effort_limit | stiffness | damping | action_scale |
|----------|------|-------------|-----------|---------|-------------|
| HIP_ROLL | leg_[lr]1 | 101.6 | 60 | 6 | 0.4233 |
| HIP_YAW | leg_[lr]2 | 56.8 | 60 | 6 | 0.2367 |
| HIP_PITCH | leg_[lr]3 | 105.6 | 80 | 6 | 0.3300 |
| KNEE | leg_[lr]4 | 224.0 | 95 | 6 | 0.5895 |
| ANKLE_PITCH | leg_[lr]5 | 91.6 | 55 | 7.5 | 0.4164 |
| ANKLE_ROLL | leg_[lr]6 | 57.0 | 55 | 7.5 | 0.2591 |
| WAIST | waist_yaw | 81.6 | 40 | 4 | 0.5100 |
| ARM_PITCH | zarm_[lr]1 | 52.8 | 20 | 3 | 0.6600 |
| ARM_ROLL | zarm_[lr]2 | 60.0 | 20 | 3 | 0.7500 |
| ARM_YAW | zarm_[lr]3 | 45.6 | 20 | 3 | 0.5700 |
| ARM_ELBOW | zarm_[lr]4 | 60.0 | 20 | 3 | 0.7500 |
| WRIST_YAW | zarm_[lr]5 | 11.0 | 15 | 3 | 0.1833 |
| WRIST_ROLL | zarm_[lr]6 | 11.0 | 15 | 3 | 0.1833 |
| WRIST_PITCH | zarm_[lr]7 | 11.0 | 15 | 3 | 0.1833 |

> action_scale = 0.25 × effort_limit / stiffness（对应 IsaacLab 的 `action_scale=0.25`）

### 3.2 站立关键帧

```python
pos = (0, 0, 0.925)
joint_pos = {
    "leg_[lr]3_joint": -0.4,   # 髋关节弯曲
    "leg_[lr]4_joint":  0.69,  # 膝关节弯曲
    "leg_[lr]5_joint": -0.33,  # 踝关节
    其余关节: 0.0
}
```

### 3.3 碰撞配置

仅脚底碰撞，condim=3，摩擦=0.6：
```python
FEET_ONLY_COLLISION = CollisionCfg(
    geom_names_expr=(r"^((left|right)_foot\d_collision)$",),
    contype=0, conaffinity=1, condim=3, priority=1, friction=(0.6,),
)
```

---

## 4. MJCF 模型 (s54.xml)

### 4.1 与原版 biped_s52.xml 的差异

| 项目 | biped_s52.xml (原版) | s54.xml (MJLab) |
|------|---------------------|-----------------|
| 执行器 | `<motor>` 直接力矩 | **无**（Python定义） |
| 夹爪 | 完整4-bar linkage | **移除** |
| 头部关节 | zhead_1/2_joint | **移除**（固定腰部） |
| 相机 | 3个 | **移除** |
| 传感器命名 | BodyVel, BodyGyro | imu_lin_vel, imu_ang_vel |
| 脚部碰撞 | 无名球体 | left/right_foot{1-6}_collision |
| 腱/等式约束 | 夹爪用 | **移除** |

### 4.2 模型统计

```
Bodies:    29 | Joints: 28 (1 freejoint + 27 revolute) | Actuators: 0 (Python定义) | Sensors: 57
```

---

## 5. 环境配置 (env_cfgs.py)

### 5.1 仿真参数

```
dt=0.005s  decimation=4  episode=20s
ccd_iterations=50  nconmax=20  njmax=500  contact_sensor_maxmatch=64
```

### 5.2 观测空间

#### Actor (280 dims, 有噪声)

| 观测项 | 维度 | 噪声 | 来源 |
|--------|------|------|------|
| base_lin_vel | 3 | ±0.5 | IMU |
| base_ang_vel | 3 | ±0.2 | IMU |
| projected_gravity | 3 | ±0.05 | imu_quat |
| joint_pos | 27 | ±0.01 | 编码器 |
| joint_vel | 27 | ±1.5 | 编码器 |
| actions | 27 | 无 | 上一步动作 |
| command | 4 | 无 | 速度指令 |
| height_scan | 186 | ±0.1 | RayCast 17×11, scale=0.2 |

#### Critic (292 dims, 无噪声)

= Actor全量（height_scan无噪声） + foot_height(2) + foot_air_time(2) + foot_contact(2) + foot_contact_forces(6)

### 5.3 速度指令

```
lin_vel_x: (-1.0, 1.0) m/s | lin_vel_y: (-0.5, 0.5) m/s
ang_vel_z: (-1.0, 1.0) rad/s | heading: (-π, π) | resampling: 5.0s
```

### 5.4 奖励配置

| 奖励项 | 权重 | 说明 |
|--------|------|------|
| track_linear_velocity | +2.0 | 线速度跟踪 |
| track_angular_velocity | +2.0 | 角速度跟踪 |
| upright | +1.0 | 保持直立 |
| variable_posture | +1.0 | 姿态（速度自适应STD） |
| body_ang_vel | -0.05 | 角速度惩罚 |
| angular_momentum | 0.0 | 角动量（暂禁用） |
| dof_pos_limits | -1.0 | 关节限位 |
| action_rate_l2 | -0.1 | 动作变化率 |
| foot_clearance | -2.0 | 脚底离地 |
| foot_swing_height | -0.25 | 摆动高度 |
| foot_slip | -0.1 | 脚底滑动 |
| soft_landing | -1e-5 | 着地冲击 |

### 5.5 姿态奖励 STD

```python
std_standing = {".*": 0.05}                                    # 站立：全部紧
std_walking  = {"leg_[lr]3": 0.3, "leg_[lr]4": 0.35, ...}      # 行走：腿松腰紧
std_running  = {"leg_[lr]3": 0.5, "leg_[lr]4": 0.6, ...}       # 跑步：更自由
```

### 5.6 域随机化

| 事件 | 模式 | 参数 |
|------|------|------|
| reset_base | reset | 位置±0.5m, yaw±π |
| reset_robot_joints | reset | 关节偏移0 |
| push_robot | interval 1-3s | 速度±0.5m/s |
| foot_friction | startup | 0.3~1.2 |
| encoder_bias | startup | ±0.015 |
| base_com | startup | COM±0.025m |

### 5.7 地形

`ROUGH_TERRAINS_CFG`: 10×20=200块，8m×8m，含 flat(20%) + 楼梯(40%) + 斜坡(20%) + 粗糙(10%) + 波浪(10%)。课程学习 max_init_terrain_level=5。

### 5.8 终止条件

`time_out`(20s) | `fell_over`(倾斜>70°) | `out_of_terrain_bounds`

---

## 6. RL 配置 (rl_cfg.py)

### PPO 超参

```
lr=1e-3(adaptive)  clip=0.2  entropy=0.005  gamma=0.99  lam=0.95  kl=0.01
epochs=5  batches=4  grad_norm=1.0  steps_per_env=24  max_iter=60000  save=300
```

### 网络结构

```
Actor:  obs(280) → norm → 512→256→128 → mean(27) + std(scalar) → N(μ,σ²)
Critic: obs(292) → norm → 512→256→128 → 1 (value)
激活: ELU | 初始化std: 1.0 | obs归一化: running empirical
```

---

## 7. 与 IsaacLab 的关键差异

### 7.1 功能缺失

| 功能 | IsaacLab S54 | MJLab S54 |
|------|-------------|-----------|
| 执行器延迟 | 0-4步 | ❌ 无 |
| 对称性增强 | SymmetryAug | ❌ 无 |
| 注意力编码器 | AME2Encoder | ❌ height_scan直接展平 |
| 观测历史 | history_length=5 | ❌ 无 |
| root_angmom | 有 | ❌ 无(angular_momentum=0) |

### 7.2 height_scan 处理差异

**IsaacLab**: AME2 注意力编码器 (1D Conv + Multi-Head Attention) → 紧凑空间特征
**MJLab**: 186维直接展平拼入280维MLP输入，无空间编码

### 7.3 显存对比

| 框架 | envs/24GB | 原因 |
|------|----------|------|
| IsaacLab (PhysX) | ~10240 | GPU实例化，共享模型 |
| MJLab (MuJoCo Warp) | ~4096 | 每env独立状态 |

---

## 8. 配置修改指南

### CLI 覆盖（不改文件）

```bash
--env.scene.num-envs 2048              # 环境数
--agent.max-iterations 10000            # 迭代数
--agent.algorithm.learning-rate 3e-4    # 学习率
--agent.actor.hidden-dims 256 128 64    # 网络结构
--env.commands.twist.ranges.lin-vel-x "-1.5 2.0"  # 速度范围
```

### Python 文件修改

| 目标 | 文件 |
|------|------|
| 奖励权重/STD | `env_cfgs.py` |
| 速度指令 | `env_cfgs.py` |
| 仿真参数 | `env_cfgs.py` |
| PD增益/站姿 | `s54_constants.py` |
| 关节限制 | `s54.xml` |
| 网络结构/PPO | `rl_cfg.py` |

---

## 9. 验证测试

```bash
# 导入测试
python -c "from mjlab.asset_zoo.robots.kuavo_s54 import get_s54_robot_cfg; print('OK')"

# 任务注册测试
python -c "import mjlab.tasks; from mjlab.tasks.registry import list_tasks; print(list_tasks())"

# 冒烟测试 (4 envs)
python -c "
import os; os.environ['MUJOCO_GL']='egl'; os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch, mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
cfg = load_env_cfg('Mjlab-Velocity-Rough-Kuavo-S54')
cfg.scene.num_envs = 4; cfg.episode_length_s = 2.0
env = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
obs, _ = env.reset()
obs, r, _, _, _ = env.step(torch.zeros(4, 27, device='cuda:0'))
print(f'OK! actor={obs[\"actor\"].shape}, reward={r.mean():.4f}')
env.close()
"
```

# 常用指令
  
  ## 方式一：本地显示
```bash
  python -m mjlab.scripts.play Mjlab-Velocity-Rough-Kuavo-S54 \
      --wandb-run-path <entity>/<project>/<run_id>
```
  MuJoCo 原生窗口会自动打开，可以用鼠标拖拽旋转/缩放视角。


  ## 方式二：无显示器 / 远程服务器（Viser Web Viewer）
```bash
  python -m mjlab.scripts.play Mjlab-Velocity-Rough-Kuavo-S54 \
      --wandb-run-path <entity>/<project>/<run_id> \
      --viewer viser
```
  终端会打印一个本地 URL（默认
  http://localhost:8080），浏览器打开即可观看，还支持运行中切换 checkpoint。

  常用参数
```bash
  python -m mjlab.scripts.play Mjlab-Velocity-Rough-Kuavo-S54 \
      --wandb-run-path <run_path> \       # W&B 运行路径
      --num-envs 4 \                      # 同时可视化 4 个环境
      --viewer viser \                    # native / viser / auto
      --video \                           # 录制视频到 logs/rsl_rl/ 下
      --video-length 400                  # 视频帧数
```
  如果不用 WandB，直接指定本地 checkpoint
```bash
  python -m mjlab.scripts.play Mjlab-Velocity-Rough-Kuavo-S54 \
      --checkpoint-file /path/to/logs/rsl_rl/<experiment>/<run>/model_3000.pt
```
  这种方式不需要 --wandb-run-path，但需要手动给出 .pt 文件的完整路径。

  找到你的 checkpoint

  训练日志默认保存在：

  logs/rsl_rl/<experiment_name>/YYYY-MM-DD_HH-MM-SS_<run_name>/
  ├── model_50.pt
  ├── model_100.pt
  ├── ...
  └── params/
      ├── env.yaml
      └── agent.yaml

  experiment_name 在 tasks/velocity/config/kuavo_s54/rl_cfg.py 中的
  RslRlOnPolicyRunnerCfg.experiment_name 字段定义。你可以用 --agent.load-run 和
  --agent.load-checkpoint 来指定加载哪个：

  # 加载最新一次训练的最新 checkpoint
  python -m mjlab.scripts.play Mjlab-Velocity-Rough-Kuavo-S54 \
      --checkpoint-file logs/rsl_rl/<experiment_name>/<run_dir>/model_<step>.pt

# ONNX导出
● mjlab 有内置的 ONNX 导出功能，训练过程中会自动导出，也可以手动导出。

  自动导出

  训练时每次保存 checkpoint（S54 默认每 300
  次迭代），VelocityOnPolicyRunner.save() 会自动：

  1. 保存 .pt checkpoint
  2. 调用 export_policy_to_onnx() 导出 policy.onnx（opset 18）
  3. 用 attach_metadata_to_onnx() 附加关节名、PD 增益、action_scale 等元数据
  4. 上传到 WandB（如果启用）

  ONNX 文件和 .pt 文件保存在同一目录：
  logs/rsl_rl/kuavo_s54_velocity/<run_dir>/
  ├── model_300.pt
  ├── model_300.onnx      ← 自动生成
  ├── model_600.pt
  ├── model_600.onnx      ← 自动生成
  └── ...

  手动导出

  如果想从已有的 .pt checkpoint 手动导出 ONNX，可以用以下 Python 脚本：

  import torch
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper

  ## 配置
  task_id = "Mjlab-Velocity-Rough-Kuavo-S54"
  checkpoint_path = "logs/rsl_rl/kuavo_s54_velocity/<run_dir>/model_3000.pt"

  ## 创建环境和 runner
  env_cfg = load_env_cfg(task_id)
  env_cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
  rl_cfg = load_rl_cfg(task_id)
  runner_cls = load_runner_cls(task_id)
  runner = runner_cls(
      env=RslRlVecEnvWrapper(env),
      train_cfg=rl_cfg.__dict__,
      device="cuda:0",
  )

  ## 加载 checkpoint
  runner.load(checkpoint_path)

  ## 导出 ONNX
  export_dir = "/".join(checkpoint_path.rsplit("/", 1)[:-1])

  核心代码位置

  ┌───────────────────────────────┬───────────────────────────────────────┐
  │             文件              │                 作用                  │
  ├───────────────────────────────┼───────────────────────────────────────┤
  │ rl/runner.py:34-58            │ export_policy_to_onnx() — 调用        │
  │                               │ torch.onnx.export()                   │
  ├───────────────────────────────┼───────────────────────────────────────┤
  │ rl/exporter_utils.py          │ 元数据附加（关节名、PD参数、action_sc │
  │                               │ ale）                                 │
  ├───────────────────────────────┼───────────────────────────────────────┤
  │ tasks/velocity/rl/runner.py:1 │ VelocityOnPolicyRunner.save() —       │
  │ 4-27                          │ 训练时自动调用                        │
  └───────────────────────────────┴───────────────────────────────────────┘
  
  关键实现就是通过 rsl-rl 的 .as_onnx() 方法获取 ONNX 兼容模型，然后用
  torch.onnx.export() 以 opset 18 导出。




# todo
1. 碰撞当前velocity任务只考虑了足底碰撞，后续还要增加其他