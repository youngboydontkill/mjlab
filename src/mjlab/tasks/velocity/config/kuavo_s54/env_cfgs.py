"""Kuavo S54 velocity environment configurations."""

from mjlab.asset_zoo.robots import (
  S54_ACTION_SCALE,
  get_s54_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg


def kuavo_s54_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Kuavo S54 rough terrain velocity configuration."""
  cfg = make_velocity_env_cfg()

  # S54 is bipedal with feet-only collision — use lighter sim params than G1
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = 20
  cfg.sim.njmax = 500

  cfg.scene.entities = {"robot": get_s54_robot_cfg()}

  # Set raycast sensor frame to S54 base_link.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = "base_link"

  # Foot sites and collision geom names for S54.
  site_names = ("l_ft_frame", "r_ft_frame")
  geom_names = tuple(
    f"{side}_foot{i}_collision"
    for side in ("left", "right")
    for i in range(1, 7)
  )

  # Wire foot height scan to per-foot sites.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in site_names
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(leg_l6_link|leg_r6_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (feet_ground_cfg,)

  # Self-collision detection sensor
  body_self_collision_cfg = ContactSensorCfg(
    name="body_self_collision",
    primary=ContactMatch(mode="subtree", pattern="waist_yaw", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="waist_yaw", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors += (body_self_collision_cfg,)

  # Body-ground contact sensor for termination when torso falls
  body_ground_cfg = ContactSensorCfg(
    name="body_ground_contact",
    primary=ContactMatch(mode="subtree", pattern=r"^waist_yaw$", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )
  cfg.scene.sensors += (body_ground_cfg,)

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  # Set per-joint action scale.
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = S54_ACTION_SCALE

  cfg.viewer.body_name = "waist_yaw"

  # Configure velocity commands matching IsaacLab S54 config.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.resampling_time_range = (5.0, 5.0)
  twist_cmd.ranges.lin_vel_x = (-1.0, 1.0)
  twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
  twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)
  twist_cmd.viz.z_offset = 1.0

  # Foot friction geom names for domain randomization.
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("waist_yaw",)

  # Posture STDs for S54 joints.
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    r"leg_[lr]1_joint": 0.15,
    r"leg_[lr]2_joint": 0.15,
    r"leg_[lr]3_joint": 0.3,
    r"leg_[lr]4_joint": 0.35,
    r"leg_[lr]5_joint": 0.25,
    r"leg_[lr]6_joint": 0.1,
    r"waist_yaw_joint": 0.2,
    r"zarm_[lr]1_joint": 0.15,
    r"zarm_[lr]2_joint": 0.15,
    r"zarm_[lr]3_joint": 0.1,
    r"zarm_[lr]4_joint": 0.15,
    r"zarm_[lr]5_joint": 0.3,
    r"zarm_[lr]6_joint": 0.3,
    r"zarm_[lr]7_joint": 0.3,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r"leg_[lr]1_joint": 0.2,
    r"leg_[lr]2_joint": 0.2,
    r"leg_[lr]3_joint": 0.5,
    r"leg_[lr]4_joint": 0.6,
    r"leg_[lr]5_joint": 0.35,
    r"leg_[lr]6_joint": 0.15,
    r"waist_yaw_joint": 0.3,
    r"zarm_[lr]1_joint": 0.5,
    r"zarm_[lr]2_joint": 0.2,
    r"zarm_[lr]3_joint": 0.15,
    r"zarm_[lr]4_joint": 0.35,
    r"zarm_[lr]5_joint": 0.3,
    r"zarm_[lr]6_joint": 0.3,
    r"zarm_[lr]7_joint": 0.3,
  }

  cfg.rewards["upright"].params["asset_cfg"].body_names = ("waist_yaw",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("waist_yaw",)

  for reward_name in ["foot_clearance", "foot_slip"]:
    cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names

  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["angular_momentum"].weight = 0.0  # root_angmom sensor unavailable
  cfg.rewards["air_time"].weight = 0.0

  # Self-collision penalty
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    params={"sensor_name": "body_self_collision", "force_threshold": 10.0},
    weight=-1.0,
  )

  # Terminate when torso (waist_yaw_link subtree) hits the ground.
  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={
      "sensor_name": "body_ground_contact",
      "force_threshold": 10.0,
    },
  )


  # Play mode overrides.
  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )
    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg
