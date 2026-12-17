"""OpenSpiRobs-profile tail with orthogonal fins and antagonistic cables."""

import json
import math
from pathlib import Path

import mujoco

from .tyranno_appearance import DARK_GREEN


DESIGN_PATH = Path(__file__).resolve().parents[3] / "hardware/tiny_arms_v1/spiral_tail_design.json"
MOUNT = (-.077, 0., -.014)
DRUM_RADIUS = .006
# Braided/nylon tendon through 32 TPU guide holes: stiffer than rubber-band
# 160 N/m and includes guide-hole viscous damping & capstan Coulomb friction.
CABLE_STIFFNESS = 600.
CABLE_DAMPING = .35
CABLE_FRICTIONLOSS = .25
TPU_FRICTION = (.75, .005, .0001)
SERVO_FRICTIONLOSS = .0035
DRUM_MASS_KG = .0008
RIB_COLOR = (.37, .57, .26, 1.)
# Axis configuration is ordered pitch, then yaw. Positions are trunk-local.
# Each FS0307 case is oriented so its real output spline is coaxial with its
# drum, with zero overlap against the battery, XIAO/BEC, or the other drive.
DRIVES = (
    ("pitch", ("upper", "lower"), (-.0625, .0140, -.0100), (-.0665, 0., -.0100),
     ((.97, .62, .16, 1.), (.25, .69, .94, 1.))),
    ("yaw", ("left", "right"), (-.0665, 0., .0155), (-.0625, 0., .0015),
     ((.96, .38, .48, 1.), (.76, .85, .31, 1.))),
)


def load_design(axes=2):
    design = json.loads(DESIGN_PATH.read_text())
    design["axes"] = axes
    if axes == 2:
        design["body_mass_g_assumed"] = design["cross_body_mass_g_assumed"]
    return design


def drive_names(axis):
    return tuple(f"spiral_tail_{axis}_{part}" for part in ("servo_shaft", "drive_package", "spool"))


def servo_joints(design):
    return tuple(drive_names(axis)[0] for axis, *_ in DRIVES[:design["axes"]])


def hinge_names(design):
    return tuple(f"passive_spiral_tail_{axis}_{i}"
                 for i in range(1, design["links"]) for axis, *_ in DRIVES[:design["axes"]])


def add_rib(spec, body, index, length, radius, depth, mass, a, b, axes):
    contour = ((0., 0.), (a, 1.), (b, 1.), (1., 0.), (b, -1.), (a, -1.))
    vertices = [(-d * length, y, h * radius) for y in (-depth / 2, depth / 2) for d, h in contour]
    faces = []
    n = len(contour)
    for i in range(1, n - 1):
        faces.extend((0, i + 1, i, n, n + i, n + i + 1))
    for i in range(n):
        j = (i + 1) % n
        faces.extend((i, j, n + j, i, n + j, n + i))
    mesh = spec.add_mesh(name=f"spiral_tail_rib_{index}", uservert=[v for p in vertices for v in p], userface=faces)
    for axis, _, _, _, _ in DRIVES[:axes]:
        quat = (1., 0., 0., 0.) if axis == "pitch" else (math.sqrt(.5), math.sqrt(.5), 0., 0.)
        body.add_geom(name=f"spiral_tail_link_{index}_{axis}_collision", type=mujoco.mjtGeom.mjGEOM_MESH,
                      meshname=mesh.name, quat=quat, mass=mass / axes, contype=1, conaffinity=1,
                      condim=3, friction=TPU_FRICTION,
                      rgba=RIB_COLOR if axis == "pitch" else (.48, .65, .29, 1.))
    body.add_geom(name=f"spiral_tail_core_{index}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                  fromto=(.0002, 0., 0., -length - .0002, 0., 0.), size=(radius * .16, 0., 0.),
                  mass=0., contype=0, conaffinity=0, rgba=DARK_GREEN)


def add_drive(trunk, axis, case_pos, shaft_pos, package_mass):
    pitch = axis == "pitch"
    joint, case, drum = drive_names(axis)
    drive = trunk.add_body(name=case, pos=case_pos)
    # FS0307 (20 x 8.3 x 17.3 mm) oriented with its 17.3 mm height along the
    # output shaft axis (Y for pitch, Z for yaw) so the spline meets the drum.
    drive.add_geom(name=f"spiral_tail_{axis}_servo_case", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=(.010, .00865, .00415) if pitch else (.010, .00415, .00865), mass=.0044,
                   contype=1, conaffinity=1, condim=3,
                   rgba=(.18, .23, .26, 1.) if pitch else (.22, .27, .31, 1.))
    bracket_mass = max(.0005, package_mass - .0044 - DRUM_MASS_KG)
    drive.add_geom(name=f"spiral_tail_{axis}_drive_bracket", type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=(.00475, 0., -.0062) if pitch else (0., 0., .0105),
                   size=(.00775, .008, .00175) if pitch else (.009, .004, .0015),
                   mass=bracket_mass, contype=1, conaffinity=1, condim=3, rgba=DARK_GREEN)
    spool = drive.add_body(name=drum, pos=[p - q for p, q in zip(shaft_pos, case_pos)])
    spool.add_joint(name=joint, type=mujoco.mjtJoint.mjJNT_HINGE,
                    axis=(0., 1., 0.) if pitch else (0., 0., 1.), limited=True,
                    range=(-.83, .83), frictionloss=SERVO_FRICTIONLOSS)
    spool.add_geom(name=f"spiral_tail_{axis}_drum", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                   fromto=(0., -.004, 0., 0., .004, 0.) if pitch else (0., 0., -.0035, 0., 0., .0035),
                   size=(DRUM_RADIUS, 0., 0.),
                   mass=DRUM_MASS_KG, contype=1, conaffinity=1, condim=3, rgba=(.32, .38, .42, 1.))
    # Visual shaft collar bridging the FS0307 output face to the coaxial drum.
    spool.add_geom(name=f"spiral_tail_{axis}_shaft_collar", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                   fromto=(0., .004, 0., 0., .0052, 0.) if pitch else (0., 0., .0035, 0., 0., .0052),
                   size=(.0022, 0., 0.), mass=0., contype=0, conaffinity=0, rgba=(.65, .68, .70, 1.))
    return spool


def add_spiral_tail(spec, design):
    trunk = spec.body("trunk_base")
    axes = design["axes"]
    guides = {}
    points = {}

    def add_guide(body, cable, name, local, world, color, visible=False):
        body.add_site(name=name, pos=local, size=(.00085, 0., 0.),
                      rgba=color, group=2 if visible else 3)
        guides[cable].append(name)
        points[cable].append(world)

    cables = []
    for axis, pair, case_pos, shaft_pos, colors in DRIVES[:axes]:
        spool = add_drive(trunk, axis, case_pos, shaft_pos, design["drive_package_mass_g_assumed"] * .001)
        for cable, sign, color in zip(pair, (1, -1), colors):
            guides[cable], points[cable] = [], []
            cables.append((axis, cable, sign, color))
            if axis == "pitch":
                local = (0., -.002 * sign, sign * DRUM_RADIUS)
                exit_pos = (-.075, local[1], MOUNT[2] + sign * .009)
            else:
                local = (0., sign * DRUM_RADIUS, -.002 * sign)
                exit_pos = (-.075, .009 * sign, MOUNT[2] + local[2])
            anchor = tuple(p + q for p, q in zip(shaft_pos, local))
            add_guide(spool, cable, f"spiral_tail_drum_anchor_{cable}", local, anchor, color, visible=True)
            add_guide(trunk, cable, f"spiral_tail_exit_{cable}", exit_pos, exit_pos, color, visible=True)

    n = design["links"]
    scale_step = math.exp(-design["log_spiral_b"] * design["log_spiral_theta_rad"] / (n - 1))
    scale = [scale_step**i for i in range(n)]
    lengths = [design["arc_length_mm"] * .001 * s / sum(scale) for s in scale]
    weights = [s**3 for s in scale]
    # Reverse the tip-to-root profile for bodies ordered root-to-tip.
    start, end = sorted(1. - point[0] for point in design["unit_profile"] if point[1] == 1.)
    parent = trunk
    root_x = MOUNT[0]
    for i, (s, length, weight) in enumerate(zip(scale, lengths, weights)):
        pos = MOUNT if i == 0 else (-lengths[i - 1], 0., 0.)
        parent = parent.add_body(name=f"spiral_tail_link_{i}", pos=pos)
        if i:
            for axis, *_ in DRIVES[:axes]:
                parent.add_joint(name=f"passive_spiral_tail_{axis}_{i}", type=mujoco.mjtJoint.mjJNT_HINGE,
                                 axis=(0., 1., 0.) if axis == "pitch" else (0., 0., 1.),
                                 limited=True, range=(-.41, .41), stiffness=.049 * s**2,
                                 damping=.0025 * s, armature=.000001 * s,
                                 frictionloss=.0005 * s**2)
        radius = design["root_width_mm"] * .0005 * s
        depth = design["root_extrusion_mm"] * .001 * s
        mass = design["body_mass_g_assumed"] * .001 * weight / sum(weights)
        add_rib(spec, parent, i, length, radius, depth, mass, start, end, axes)
        for axis, cable, sign, color in cables:
            for guide, fraction in enumerate((start + .025, end - .025)):
                y, z = (depth * .51, radius * .86) if axis == "pitch" else (radius * .86, depth * .51)
                local = (-fraction * length, sign * y, sign * z)
                world = (root_x + local[0], local[1], MOUNT[2] + local[2])
                add_guide(parent, cable, f"spiral_tail_guide_{cable}_{i}_{guide}", local, world, color)
        root_x -= length
    parent.add_site(name="spiral_tail_tip", pos=(-lengths[-1], 0., 0.), size=(.001, 0., 0.), group=3)
    for _, name, _, color in cables:
        route = points[name]
        rest_length = sum(math.dist(a, b) for a, b in zip(route, route[1:]))
        # Slack on the released side. Only extension past the rest length
        # generates a pull, as the drums are anchored on opposite sides.
        cable = spec.add_tendon(name=f"spiral_tail_{name}_cable", width=.00045, rgba=color, group=0,
                               stiffness=CABLE_STIFFNESS, damping=CABLE_DAMPING,
                               frictionloss=CABLE_FRICTIONLOSS, springlength=(0., rest_length))
        for site in guides[name]:
            cable.wrap_site(site)


def shaft_targets(t, wave_start, wave_end):
    if not wave_start < t < wave_end:
        return (0., 0.)
    elapsed = t - wave_start
    ramp = .5 * (1 - math.cos(math.pi * min(elapsed, wave_end - t, 1.)))
    phase = 2. * math.pi * elapsed / 4.
    return (.70 * ramp * math.sin(phase), .70 * ramp * math.cos(phase))
