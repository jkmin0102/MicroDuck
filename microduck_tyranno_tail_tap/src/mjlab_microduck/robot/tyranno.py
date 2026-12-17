"""Shared simulation geometry and actuator setup for the motorized Tyranno."""

from functools import partial
import math

import mujoco
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.managers import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from .spiral_tail import add_spiral_tail, hinge_names, servo_joints
from .tyranno_appearance import CREAM, GREEN, LIGHT_GREEN, apply_face


SHOULDERS = ("tiny_arm_left_shoulder", "tiny_arm_right_shoulder")
SERVO_SIZE_MM = (20., 8.3, 17.3)
SERVO_GRAMS = 4.4
# XIAO RP2040 + 5V/3A BEC regulator + 4-servo connectors/wiring enclosure.
BOARD_SIZE_MM = (5.0, 22., 18.)
REAR_PLATE_MASS_G = 4.0
HEAD_SHELL_NET_GRAMS = {"skull": 22., "lower_jaw": 8.}
PLA_FRICTION = (.45, .005, .0001)
SERVO_FRICTIONLOSS = .0035  # ~7% of FS0307 49 mN·m stall torque (plastic gearbox).
SHOULDER_SERVOS = ("tiny_arm_left_motor_mount", "tiny_arm_right_motor_mount")
# Mounted outside the trunk shell (right_shell |y|_max ≈ 32.3 mm) to avoid
# intersecting the trunk shell and internal XL330 hip servos (y <= 27.5 mm).
ARM_SHAFT_M = (.016, .0418, .026)
ARM_ORANGE = (.97, .40, .065, 1.)
CLAW_IVORY = (.96, .87, .64, 1.)
HORN_BLUE = (.21, .63, .85, 1.)
# Coordinates relative to the shaft, in metres. The elbow and fingers are
# fixed to the horn, so the shoulder is the only degree of freedom per arm.
ELBOW = (.008, .008, -.021)
WRIST = (.030, .008, -.013)
ARM_SEGMENTS = (
    ("upper", (0., .005, 0.), ELBOW, .0048, .40, ARM_ORANGE),
    ("fore", ELBOW, WRIST, .0038, .33, ARM_ORANGE),
    ("palm", (.029, .008, -.013), (.037, .008, -.011), .0035, .10, ARM_ORANGE),
    ("inner_digit", (.036, .0050, -.011), (.044, .0035, -.011), .0022, .035, ARM_ORANGE),
    ("outer_digit", (.036, .0110, -.011), (.043, .0125, -.011), .0022, .035, ARM_ORANGE),
    ("inner_claw", (.043, .0035, -.011), (.047, .0030, -.016), .0015, .035, CLAW_IVORY),
    ("outer_claw", (.042, .0125, -.011), (.046, .0130, -.015), .0015, .035, CLAW_IVORY),
    ("horn", (0., .0045, 0.), (.005, .0055, -.011), .0030, .02, HORN_BLUE),
)
# FS0307 @ 4.8V: 0.5 kg·cm stall torque, 0.10 s/60° no-load speed, ~10°
# proportional band to stall, plastic gearbox reflected inertia.
SERVO = dict(stiffness=.28, damping=.003, armature=.000015,
             effort_limit=.5 * 9.80665 * .01, saturation_effort=.5 * 9.80665 * .01,
             velocity_limit=math.radians(60) / .1)


def motorized_spec(base_spec, arm_grams, mount_grams, board_grams, style="classic", spiral_design=None, *, head_collision=False):
    spec = base_spec()
    trunk = spec.body("trunk_base")
    servo_half_width = SERVO_SIZE_MM[1] / 2000
    arm_mass = arm_grams * .001
    for side, sign, shoulder, servo_name in zip(("left", "right"), (1, -1), SHOULDERS, SHOULDER_SERVOS):
        # Mount FS0307 outside the trunk shell on a dedicated side spacer so the
        # housing clears both the trunk shell and the internal XL330 hip servo.
        x, y, z = ARM_SHAFT_M
        housing = trunk.add_body(name=servo_name, pos=(x - .005, sign * (y - servo_half_width), z))
        housing.add_geom(name=f"tiny_arm_{side}_motor_housing", type=mujoco.mjtGeom.mjGEOM_BOX,
                         size=tuple(v / 2000 for v in SERVO_SIZE_MM), mass=.001 * SERVO_GRAMS,
                         contype=1, conaffinity=1, condim=3, friction=PLA_FRICTION,
                         rgba=(.13, .16, .19, 1.))
        if mount_grams > SERVO_GRAMS:
            mount = housing.add_body(name=f"tiny_arm_{side}_fasteners")
            mount.add_geom(name=f"tiny_arm_{side}_mount_bracket", type=mujoco.mjtGeom.mjGEOM_BOX,
                           pos=(0., -sign * (servo_half_width + .00045), 0.),
                           size=(.009, .0004, .008),
                           mass=.001 * (mount_grams - SERVO_GRAMS), contype=1, conaffinity=1,
                           condim=3, friction=PLA_FRICTION, rgba=(.22, .25, .28, 1.))
        arm = housing.add_body(name=f"tiny_arm_{side}", pos=(.005, sign * servo_half_width, 0.))
        arm.add_joint(name=shoulder, type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0., -1., 0.),
                      limited=True, range=(-math.radians(25), math.radians(25)),
                      frictionloss=SERVO_FRICTIONLOSS)
        arm.add_geom(name=f"tiny_arm_{side}_output_hub", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                     fromto=(0., 0., 0., 0., sign * .0055, 0.),
                     size=(.0048, 0., 0.), mass=arm_mass * .01, contype=1, conaffinity=1,
                     condim=3, friction=PLA_FRICTION, rgba=HORN_BLUE)
        for part, start, end, radius, fraction, color in ARM_SEGMENTS:
            x0, y0, z0 = start
            x1, y1, z1 = end
            if style == "tyranno" and part != "horn":
                # Stubbier limbs and rounded fingertips on the baby-dino style.
                x0, x1 = x0 * .78, x1 * .78
                z0, z1 = z0 * .76, z1 * .76
                if part == "upper":
                    radius *= 1.16
                elif part in ("fore", "palm"):
                    radius *= 1.12
                if part.endswith("claw"):
                    radius *= 1.65
                    color = CREAM
                else:
                    color = GREEN if part == "upper" else LIGHT_GREEN
            arm.add_geom(name=f"tiny_arm_{side}_{part}_collision", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                         fromto=(x0, sign * y0, z0, x1, sign * y1, z1), size=(radius, 0., 0.),
                         mass=arm_mass * fraction, contype=1, conaffinity=1, condim=3,
                         friction=PLA_FRICTION, rgba=color)
    # Structural rear mounting plate behind the NP-F970 battery (x_min = -46.8 mm)
    # carrying XIAO RP2040, 5V/3A BEC regulator, connectors, and wiring harness.
    plate_g = min(REAR_PLATE_MASS_G, max(0., board_grams * .25))
    elec_g = max(.1, board_grams - plate_g)
    plate = trunk.add_body(name="rear_backpack_plate", pos=(-.0485, 0., .005))
    plate.add_geom(name="rear_backpack_plate_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=(.001, .019, .028), mass=.001 * plate_g,
                   contype=1, conaffinity=1, condim=3, friction=PLA_FRICTION,
                   rgba=(.18, .22, .20, 1.))
    board = trunk.add_body(name="xiao_rp2040", pos=(-.0522, 0., .024))
    board.add_geom(name="xiao_rp2040_housing", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=tuple(v / 2000 for v in BOARD_SIZE_MM), mass=.001 * elec_g,
                   contype=1, conaffinity=1, condim=3, friction=PLA_FRICTION,
                   rgba=(.08, .19, .13, 1.))
    if style == "tyranno":
        apply_face(spec, decorative_tail=spiral_design is None)
        head = spec.body("jaw_soft")
        # jaw_soft has an explicit <inertial> in the base XML, so put the net
        # +30 g shell mass/inertia on a rigid child body (contype=0) while
        # keeping collision meshes on jaw_soft to preserve neck_pitch hinge rules.
        head_shell = head.add_body(name="tyranno_head_shell")
        for section, net_g in HEAD_SHELL_NET_GRAMS.items():
            head_shell.add_geom(name=f"tyranno_{section}_inertia", type=mujoco.mjtGeom.mjGEOM_MESH,
                                meshname=f"tyranno_{section}", mass=.001 * net_g, group=5,
                                rgba=(0., 0., 0., 0.), contype=0, conaffinity=0)
            if head_collision:
                head.add_geom(name=f"tyranno_{section}_collision", type=mujoco.mjtGeom.mjGEOM_MESH,
                              meshname=f"tyranno_{section}", mass=0., group=3,
                              rgba=(0., 0., 0., 0.), contype=1, conaffinity=1,
                              condim=3, friction=PLA_FRICTION)
    if spiral_design is not None:
        add_spiral_tail(spec, spiral_design)
    return spec


def install_motorized_appendages(cfg, args, design, *, head_collision=False):
    robot = cfg.scene.entities["robot"]
    nominal = robot.spec_fn()
    policy_joints = tuple(act.target for act in nominal.actuators)
    assert len(policy_joints) == 14
    robot.spec_fn = partial(motorized_spec, robot.spec_fn, args.arm_grams, args.mount_grams,
                            args.board_grams, args.style, design, head_collision=head_collision)
    # Keep the learned offsets and sensor delays on the same 14 servo joints.
    bam, = robot.articulation.actuators
    bam.target_names_expr = policy_joints
    robot.articulation.actuators = (bam, DcMotorActuatorCfg(target_names_expr=SHOULDERS, **SERVO))
    robot.init_state.joint_pos.update({name: 0. for name in SHOULDERS})
    if design is not None:
        robot.articulation.actuators += (DcMotorActuatorCfg(target_names_expr=servo_joints(design), **SERVO),)
        robot.init_state.joint_pos.update({name: 0. for name in servo_joints(design) + hinge_names(design)})
        tail = ContactMatch(mode="geom", pattern=r"spiral_tail_.*_collision", entity="robot")
        cfg.scene.sensors += (ContactSensorCfg(name="tail_floor", primary=tail,
                                              secondary=ContactMatch(mode="body", pattern="terrain"),
                                              fields=("found",), reduce="netforce", num_slots=1),)
    cfg.actions["joint_pos"].actuator_names = policy_joints
    for group in ("actor", "critic"):
        for name in ("joint_pos", "joint_vel"):
            term = cfg.observations[group].terms[name]
            term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=policy_joints, preserve_order=True)
    for event in cfg.events.values():
        if event is not None and event.func.__name__ == "reset_joints_by_offset":
            event.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=policy_joints, preserve_order=True)
    arm_geoms = ContactMatch(mode="geom", pattern=r"tiny_arm_(left|right)_(.*_collision|output_hub|motor_housing)", entity="robot")
    for name, secondary in (("arm_floor", ContactMatch(mode="body", pattern="terrain")),
                            ("arm_self", ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"))):
        cfg.scene.sensors += (ContactSensorCfg(name=name, primary=arm_geoms, secondary=secondary,
                                              fields=("found",), reduce="netforce", num_slots=1),)
    return policy_joints


