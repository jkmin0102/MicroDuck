"""Render the simulated FS0307/XIAO placements from the arm evaluation model."""

import argparse
from pathlib import Path
import re

from evaluate_motorized_arms import motorized_spec, mujoco
from mjlab_microduck.robot.microduck_constants import HOME_FRAME, get_allcollisions_spec
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 540, 450
CASE_COLOR = (.16, .62, .85, 1.)
BOARD_COLOR = (.12, .79, .49, 1.)


def home_pose(model):
    data = mujoco.MjData(model)
    for joint_id in range(model.njnt):
        joint = model.joint(joint_id)
        for pattern, value in HOME_FRAME.joint_pos.items():
            if re.fullmatch(pattern, joint.name):
                data.qpos[model.jnt_qposadr[joint_id]] = value
                break
    for side in ("left", "right"):
        shaft = model.joint(f"tiny_arm_{side}_shoulder").id
        data.qpos[model.jnt_qposadr[shaft]] = .20
    mujoco.mj_forward(model, data)
    return data


def render(renderer, model, data, azimuth, distance, center, cutaway=False, tendons=False, elevation=-15.):
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.azimuth = azimuth
    camera.elevation = elevation
    camera.distance = distance
    camera.lookat[:] = data.xpos[model.body("trunk_base").id] + center
    options = mujoco.MjvOption()
    options.geomgroup[:] = (1, 1, 1, 0, 0, 0)
    options.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = tendons
    renderer.update_scene(data, camera=camera, scene_option=options)
    if cutaway:
        trunk = model.body("trunk_base").id
        for geom in renderer.scene.geoms[:renderer.scene.ngeom]:
            if geom.objtype != mujoco.mjtObj.mjOBJ_GEOM:
                continue
            source = model.geom(geom.objid)
            if source.name == "spiral_tail_pitch_servo_case":
                geom.rgba[:] = (.68, .45, .92, 1.)
            elif source.name == "spiral_tail_yaw_servo_case":
                geom.rgba[:] = (.99, .70, .28, 1.)
            elif source.name.endswith("_motor_housing"):
                geom.rgba[:] = CASE_COLOR
            elif source.name == "xiao_rp2040_housing":
                geom.rgba[:] = BOARD_COLOR
            elif model.geom_bodyid[geom.objid] == trunk:
                geom.rgba[:] = (.70, .74, .79, .16)
    return Image.fromarray(renderer.render())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = motorized_spec(get_allcollisions_spec, 10., 5., 2.).compile()
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    model.vis.headlight.ambient[:] = (.43, .43, .43)
    model.vis.headlight.diffuse[:] = (.65, .65, .65)
    data = home_pose(model)
    with mujoco.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
        panels = (
            ("Refined arm shape", "Bent elbow, two hooked claws",
             render(renderer, model, data, 148., .40, (.018, 0., .035))),
            ("Shoulder cutaway", "Blue: FS0307 cases just inside the shell",
             render(renderer, model, data, 155., .25, (.017, 0., .025), cutaway=True)),
            ("Rear view", "Green: XIAO RP2040 on the back of the trunk",
             render(renderer, model, data, 27., .26, (-.020, 0., .024), cutaway=True)),
        )
    canvas = Image.new("RGB", (3 * WIDTH, HEIGHT + 78), "#10171d")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=25)
    subtitle = ImageFont.load_default(size=17)
    for i, (label, detail, panel) in enumerate(panels):
        x = i * WIDTH
        draw.text((x + 14, 9), label, font=title, fill="#eef2f4")
        canvas.paste(panel, (x, 44))
        draw.text((x + 14, 503), detail, font=subtitle, fill="#eef2f4")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)


if __name__ == "__main__":
    main()
