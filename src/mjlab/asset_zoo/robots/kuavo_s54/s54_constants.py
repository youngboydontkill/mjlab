"""Kuavo S54 robot constants for MJLab."""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

S54_XML: Path = (
    MJLAB_SRC_PATH / "asset_zoo" / "robots" / "kuavo_s54" / "xmls" / "s54.xml"
)
assert S54_XML.exists(), f"S54 XML not found at {S54_XML}"


def get_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(S54_XML))


##
# Actuator config.
# Values directly from IsaacLab KuavoS54ArticulationCfg.
##

# Leg actuators
S54_ACTUATOR_HIP_ROLL = BuiltinPositionActuatorCfg(
    target_names_expr=("leg_l1_joint", "leg_r1_joint"),
    stiffness=60.0,
    damping=6.0,
    effort_limit=101.6,
)

S54_ACTUATOR_HIP_YAW = BuiltinPositionActuatorCfg(
    target_names_expr=("leg_l2_joint", "leg_r2_joint"),
    stiffness=60.0,
    damping=6.0,
    effort_limit=56.8,
)

S54_ACTUATOR_HIP_PITCH = BuiltinPositionActuatorCfg(
    target_names_expr=("leg_l3_joint", "leg_r3_joint"),
    stiffness=80.0,
    damping=6.0,
    effort_limit=105.6,
)

S54_ACTUATOR_KNEE = BuiltinPositionActuatorCfg(
    target_names_expr=("leg_l4_joint", "leg_r4_joint"),
    stiffness=95.0,
    damping=6.0,
    effort_limit=224.0,
)

S54_ACTUATOR_ANKLE_PITCH = BuiltinPositionActuatorCfg(
    target_names_expr=("leg_l5_joint", "leg_r5_joint"),
    stiffness=55.0,
    damping=7.5,
    effort_limit=91.6,
)

S54_ACTUATOR_ANKLE_ROLL = BuiltinPositionActuatorCfg(
    target_names_expr=("leg_l6_joint", "leg_r6_joint"),
    stiffness=55.0,
    damping=7.5,
    effort_limit=57.0,
)

# Waist
S54_ACTUATOR_WAIST = BuiltinPositionActuatorCfg(
    target_names_expr=("waist_yaw_joint",),
    stiffness=40.0,
    damping=4.0,
    effort_limit=81.6,
)

# Arm actuators
S54_ACTUATOR_ARM_PITCH = BuiltinPositionActuatorCfg(
    target_names_expr=("zarm_l1_joint", "zarm_r1_joint"),
    stiffness=20.0,
    damping=3.0,
    effort_limit=52.8,
)

S54_ACTUATOR_ARM_ROLL = BuiltinPositionActuatorCfg(
    target_names_expr=("zarm_l2_joint", "zarm_r2_joint"),
    stiffness=20.0,
    damping=3.0,
    effort_limit=60.0,
)

S54_ACTUATOR_ARM_YAW = BuiltinPositionActuatorCfg(
    target_names_expr=("zarm_l3_joint", "zarm_r3_joint"),
    stiffness=20.0,
    damping=3.0,
    effort_limit=45.6,
)

S54_ACTUATOR_ARM_ELBOW = BuiltinPositionActuatorCfg(
    target_names_expr=("zarm_l4_joint", "zarm_r4_joint"),
    stiffness=20.0,
    damping=3.0,
    effort_limit=60.0,
)

S54_ACTUATOR_WRIST_YAW = BuiltinPositionActuatorCfg(
    target_names_expr=("zarm_l5_joint", "zarm_r5_joint"),
    stiffness=15.0,
    damping=3.0,
    effort_limit=11.0,
)

S54_ACTUATOR_WRIST_ROLL = BuiltinPositionActuatorCfg(
    target_names_expr=("zarm_l6_joint", "zarm_r6_joint"),
    stiffness=15.0,
    damping=3.0,
    effort_limit=11.0,
)

S54_ACTUATOR_WRIST_PITCH = BuiltinPositionActuatorCfg(
    target_names_expr=("zarm_l7_joint", "zarm_r7_joint"),
    stiffness=15.0,
    damping=3.0,
    effort_limit=11.0,
)

##
# Keyframe config.
##

STANDING_KEYFRAME = EntityCfg.InitialStateCfg(
    pos=(0, 0, 0.925),
    joint_pos={
        "leg_l1_joint": 0.0,
        "leg_r1_joint": 0.0,
        "leg_l2_joint": 0.0,
        "leg_r2_joint": 0.0,
        "leg_l3_joint": -0.4,
        "leg_r3_joint": -0.4,
        "leg_l4_joint": 0.69,
        "leg_r4_joint": 0.69,
        "leg_l5_joint": -0.33,
        "leg_r5_joint": -0.33,
        "leg_l6_joint": 0.0,
        "leg_r6_joint": 0.0,
        "waist_yaw_joint": 0.0,
        "zarm_l1_joint": 0.0,
        "zarm_l2_joint": 0.0,
        "zarm_l3_joint": 0.0,
        "zarm_l4_joint": 0.0,
        "zarm_l5_joint": 0.0,
        "zarm_l6_joint": 0.0,
        "zarm_l7_joint": 0.0,
        "zarm_r1_joint": 0.0,
        "zarm_r2_joint": 0.0,
        "zarm_r3_joint": 0.0,
        "zarm_r4_joint": 0.0,
        "zarm_r5_joint": 0.0,
        "zarm_r6_joint": 0.0,
        "zarm_r7_joint": 0.0,
    },
    joint_vel={".*": 0.0},
)

##
# Collision config.
##

FEET_ONLY_COLLISION = CollisionCfg(
    geom_names_expr=(r"^((left|right)_foot\d_collision)$",),
    contype=0,
    conaffinity=1,
    condim=3,
    priority=1,
    friction=(0.6,),
)

# Body parts collision for self-collision detection
# All body collisions use contype=4, conaffinity=4 for self-collision
BODY_PARTS_COLLISION = CollisionCfg(
    geom_names_expr=(
        r"^torso_collision$",
        r"^waist_collision$",
        r"^(left|right)_thigh_collision$",
        r"^(left|right)_shank_collision$",
        r"^(left|right)_upper_arm_collision$",
        r"^(left|right)_forearm_collision$",
    ),
    contype=4,
    conaffinity=4,
    condim=3,
    priority=1,
    friction=(0.6,),
)

##
# Final config.
##

S54_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        S54_ACTUATOR_HIP_ROLL,
        S54_ACTUATOR_HIP_YAW,
        S54_ACTUATOR_HIP_PITCH,
        S54_ACTUATOR_KNEE,
        S54_ACTUATOR_ANKLE_PITCH,
        S54_ACTUATOR_ANKLE_ROLL,
        S54_ACTUATOR_WAIST,
        S54_ACTUATOR_ARM_PITCH,
        S54_ACTUATOR_ARM_ROLL,
        S54_ACTUATOR_ARM_YAW,
        S54_ACTUATOR_ARM_ELBOW,
        S54_ACTUATOR_WRIST_YAW,
        S54_ACTUATOR_WRIST_ROLL,
        S54_ACTUATOR_WRIST_PITCH,
    ),
    soft_joint_pos_limit_factor=0.9,
)


def get_s54_robot_cfg() -> EntityCfg:
    """Get a fresh S54 robot configuration instance."""
    return EntityCfg(
        init_state=STANDING_KEYFRAME,
        collisions=(FEET_ONLY_COLLISION, BODY_PARTS_COLLISION),
        spec_fn=get_spec,
        articulation=S54_ARTICULATION,
    )


# Action scale: 0.25 * effort_limit / stiffness per joint group
# This matches the IsaacLab action_scale=0.25 config
S54_ACTION_SCALE: dict[str, float] = {}
for _a in S54_ARTICULATION.actuators:
    assert isinstance(_a, BuiltinPositionActuatorCfg)
    _e = _a.effort_limit
    _s = _a.stiffness
    _names = _a.target_names_expr
    assert _e is not None
    for _n in _names:
        S54_ACTION_SCALE[_n] = 0.25 * _e / _s
