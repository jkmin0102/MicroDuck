"""Non-colliding concept shell for the articulated Microduck head."""

import math

import mujoco


GREEN = (.48, .65, .26, 1.)
LIGHT_GREEN = (.65, .77, .39, 1.)
DARK_GREEN = (.28, .43, .14, 1.)
CREAM = (.96, .86, .62, 1.)
WHITE = (1., .98, .91, 1.)
INK = (.045, .068, .062, 1.)
SMILE = (.17, .31, .16, 1.)
BLUSH = (.91, .65, .42, 1.)
MOUTH_COLOR = (.38, .13, .16, 1.)
TONGUE = (.92, .45, .47, 1.)
FOOT_BROWN = (.36, .235, .18, 1.)
SOLE_BROWN = (.22, .15, .13, 1.)

# Longitudinal stations in mm: forward position, half-width, lower edge, top.
SKULL = (
    (-45, 4, 23, 34), (-42, 23, 7, 51), (-33, 37, -2, 64),
    (-17, 44, -5, 70), (4, 45, -5, 71), (24, 44, -5, 68),
    (40, 41, -5, 62), (55, 39, -6, 54), (68, 37, -7, 48),
    (78, 36, -9, 45), (91, 34, -10, 43), (100, 29, -9, 41),
    (105, 23, -8, 38), (108, 17, -4, 34), (109, 12, 1, 30),
)
LOWER_JAW = (
    (-40, 3, -10, -4), (-32, 25, -12, -1), (-17, 36, -13, 0),
    (5, 39, -15, 1), (26, 37, -17, -4), (46, 34, -22, -12),
    (67, 30, -27, -20), (84, 25, -27, -22),
    (98, 17, -25, -20), (103, 4, -22, -18),
)
MOUTH = (
    (18, 27, -19, -2), (35, 31, -23, -3), (55, 30, -29, -4),
    (72, 27, -30, -5), (89, 22, -28, -7), (100, 13, -23, -8), (104, 3, -19, -10),
)

# The tail is visual only. The first station sits inside the lower trunk;
# XIAO remains above its root. Values are trunk-local millimetres.
TAIL = (
    (-36, -18, 12, 13), (-46, -21, 17, 16), (-62, -26, 15, 14),
    (-79, -29, 12, 11), (-96, -26, 9.8, 8.9), (-111, -19, 7.3, 6.8),
    (-125, -9, 4.7, 5.), (-135, 3, 2.7, 3.2), (-139, 13, .65, 1.1),
)


def head_coordinates(forward, side, up):
    """Design coordinates in mm to jaw_soft coordinates in meters."""
    return (up * .001, side * .001, -forward * .001)


def visual(body, name, kind, color, **shape):
    body.add_geom(name="tyranno_" + name, type=kind, rgba=color,
                  mass=0., contype=0, conaffinity=0, group=2, **shape)


def loft(spec, body, name, stations, color, exponent=.83, camera_bore=False):
    sides = 28
    vertices = []
    for position, width, bottom, top in stations:
        mean, radius = (top + bottom) / 2, (top - bottom) / 2
        for i in range(sides):
            angle = 2 * math.pi * i / sides
            c, s = math.cos(angle), math.sin(angle)
            side = width * math.copysign(abs(c)**exponent, c)
            up = mean + radius * math.copysign(abs(s)**exponent, s)
            vertices.extend(head_coordinates(position, side, up))
    faces = []
    for row in range(len(stations) - 1):
        for i in range(sides):
            a, a_next = row * sides + i, row * sides + (i + 1) % sides
            b, b_next = a + sides, a_next + sides
            faces.extend((a, a_next, b_next, a, b_next, b))
    last = (len(stations) - 1) * sides
    for i in range(1, sides - 1):
        faces.extend((0, i + 1, i))
    if camera_bore:
        # Keep the actual lens inside a clear forward-facing opening.
        bore = len(vertices) // 3
        for forward, radius in ((47., 8.8), (68., 9.), (109., 10.5)):
            for i in range(sides):
                angle = 2 * math.pi * i / sides
                vertices.extend(head_coordinates(forward, radius * math.cos(angle),
                                                 15.5 + radius * math.sin(angle)))
        front = bore + 2 * sides
        for i in range(sides):
            j = (i + 1) % sides
            faces.extend((last + i, last + j, front + j, last + i, front + j, front + i))
            for row in (bore, bore + sides):
                a, b, c, d = row + i, row + j, row + i + sides, row + j + sides
                faces.extend((a, d, b, a, c, d))
        for i in range(1, sides - 1):
            faces.extend((bore, bore + i, bore + i + 1))
    else:
        for i in range(1, sides - 1):
            faces.extend((last, last + i, last + i + 1))
    mesh = spec.add_mesh(name="tyranno_" + name, uservert=vertices, userface=faces)
    visual(body, name, mujoco.mjtGeom.mjGEOM_MESH, color, meshname=mesh.name)


def eye_detail(body, side, sign):
    turn = -sign * math.radians(37.) / 2
    eye_quat = (math.cos(turn), math.sin(turn), 0., 0.)

    def oval(name, u, v, w, radii, color, eye=False):
        visual(body, f"{side}_{name}", mujoco.mjtGeom.mjGEOM_ELLIPSOID, color,
               pos=head_coordinates(u, sign * v, w), size=tuple(r * .001 for r in radii),
               quat=eye_quat if eye else (1., 0., 0., 0.))

    oval("eye_surround", 39., 35., 48., (14., 7., 14.), LIGHT_GREEN, eye=True)
    oval("eye_white", 43., 38.2, 48., (12.5, 6.3, 11.6), WHITE, eye=True)
    oval("pupil", 47.5, 41.1, 47.6, (8.6, 2.85, 7.5), INK, eye=True)
    oval("eye_glint", 50.1, 42.2, 51.8, (2.5, 1.1, 2.3), WHITE, eye=True)
    oval("eye_glint_small", 47., 43.1, 45.1, (1., .65, 1.), WHITE, eye=True)
    oval("blush", 48., 39., 18., (3.1, 2.3, 6.4), BLUSH)
    oval("nostril", 95., 29., 28., (2.8, 2.3, 3.4), SMILE)


def mouth_detail(body, side, sign):
    for i, (u, v, w, length) in enumerate(((58, 29., -5, 5.2), (70, 27.5, -6.5, 6.),
                                          (82, 25., -8, 5.3), (92, 21.5, -9, 4.3))):
        visual(body, f"{side}_tooth_{i}", mujoco.mjtGeom.mjGEOM_CAPSULE, WHITE,
               size=(.0018, 0., 0.), fromto=(*head_coordinates(u, sign * v, w),
                                            *head_coordinates(u - 1.4, sign * (v - .9), w - length)))


def tail_mesh(spec, trunk, name, stations, color, arc=(0., 2 * math.pi)):
    """Draw a tapered closed sweep, or a thin colored patch on the sweep."""
    is_patch = arc != (0., 2 * math.pi)
    sides = 14 if is_patch else 28
    angles = [arc[0] + (arc[1] - arc[0]) * i / (sides - int(is_patch)) for i in range(sides)]
    contour = [(a, 1.012 if is_patch else 1.) for a in angles]
    if is_patch:
        contour += [(a, .93) for a in reversed(angles)]
    count = len(contour)
    vertices = []
    for x, z, width, height in stations:
        for angle, scale in contour:
            vertices.extend((x * .001, width * scale * math.cos(angle) * .001,
                             (z + height * scale * math.sin(angle)) * .001))
    faces = []
    for row in range(len(stations) - 1):
        for i in range(count):
            a, b = row * count + i, row * count + (i + 1) % count
            c, d = a + count, b + count
            faces.extend((a, d, b, a, c, d))
    first = 0
    last = (len(stations) - 1) * count
    if is_patch:
        for i in range(sides - 1):
            opposite = count - 1 - i
            faces.extend((i, i + 1, opposite - 1, i, opposite - 1, opposite,
                          last + i, last + opposite - 1, last + i + 1,
                          last + i, last + opposite, last + opposite - 1))
    else:
        for i in range(1, count - 1):
            faces.extend((first, i, i + 1, last, last + i + 1, last + i))
    mesh = spec.add_mesh(name="tyranno_" + name, uservert=vertices, userface=faces)
    visual(trunk, name, mujoco.mjtGeom.mjGEOM_MESH, color, meshname=mesh.name)


def apply_tail(spec, trunk):
    tail_mesh(spec, trunk, "tail", TAIL, GREEN)
    tail_mesh(spec, trunk, "tail_belly", TAIL[1:-1], CREAM, arc=(3.48, 5.94))
    for i, (index, width) in enumerate(((2, .31), (3, .30), (4, .28), (5, .24), (6, .22))):
        section = TAIL[index]
        before, after = TAIL[index - 1], TAIL[index + 1]
        start = tuple(v + width * (u - v) for v, u in zip(section, before))
        end = tuple(v + width * (u - v) for v, u in zip(section, after))
        tail_mesh(spec, trunk, f"tail_stripe_{i}", (start, section, end), DARK_GREEN, arc=(.30, 2.84))


def apply_face(spec, *, decorative_tail=True):
    head = spec.body("jaw_soft")
    # Hide only the old rendered shells and internal hardware. Keep the
    # camera lens visible above the nose, and retain every physics geom.
    for geom in head.geoms:
        if geom.group == 2 and geom.meshname != "lens":
            geom.group = 5
    loft(spec, head, "skull", SKULL, GREEN, camera_bore=True)
    loft(spec, head, "lower_jaw", LOWER_JAW, CREAM)
    # Recess the dark cavity from the cheeks so the lower lip and tongue read
    # separately when the head is viewed from the side.
    throat = tuple((x, width * .72, low, high) for x, width, low, high in MOUTH)
    loft(spec, head, "open_mouth", throat, MOUTH_COLOR)
    visual(head, "tongue", mujoco.mjtGeom.mjGEOM_ELLIPSOID, TONGUE,
           pos=head_coordinates(81., 0., -22.), size=(.005, .024, .019))
    for side, sign in (("left", 1), ("right", -1)):
        eye_detail(head, side, sign)
        mouth_detail(head, side, sign)
    trunk = spec.body("trunk_base")
    visual(trunk, "belly_patch", mujoco.mjtGeom.mjGEOM_ELLIPSOID, CREAM,
           pos=(.029, 0., .004), size=(.009, .026, .024))
    if decorative_tail:
        apply_tail(spec, trunk)
    green_materials = ("left_shell_material", "right_shell_material", "upper_leg_left_material",
                       "upper_leg_right_material", "leg_material", "neck_material", "neck_pitch_material")
    for material in spec.materials:
        if material.name in green_materials:
            material.rgba = GREEN
        elif material.name in ("foot_left_material", "foot_right_material", "ankle_left_material", "ankle_right_material"):
            material.rgba = FOOT_BROWN
        elif material.name in ("sole_left_material", "sole_right_material"):
            material.rgba = SOLE_BROWN
