"""Render three review views from the same model used for the walking demo."""

import argparse
from pathlib import Path

from evaluate_motorized_arms import motorized_spec, mujoco
from mjlab_microduck.robot.microduck_constants import get_allcollisions_spec
from PIL import Image, ImageDraw, ImageFont
from render_tyranno_mounts import HEIGHT, WIDTH, home_pose, render
from mjlab_microduck.robot.spiral_tail import DRIVES, load_design


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--spiral-tail", action="store_true")
    parser.add_argument("--tail-axes", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    design = load_design(args.tail_axes) if args.spiral_tail else None
    model = motorized_spec(get_allcollisions_spec, 10., 5., 2., style="tyranno", spiral_design=design).compile()
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    model.vis.headlight.ambient[:] = (.45, .45, .45)
    model.vis.headlight.diffuse[:] = (.68, .68, .68)
    data = home_pose(model)
    with mujoco.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
        if design is not None and design["axes"] == 2:
            views = (
                ("Tyranno with four-cable tail",
                 render(renderer, model, data, 225., .52, (-.041, 0., .038), tendons=True)),
                ("90-degree fins and cable guides",
                 render(renderer, model, data, 23., .20, (-.113, 0., -.015), tendons=True, elevation=-26.)),
                ("Pitch (purple) | Yaw (gold) | XIAO (green)",
                 render(renderer, model, data, 31., .22, (-.062, 0., .012), cutaway=True, tendons=True)),
            )
        elif design is not None:
            views = (
                ("Tyranno side profile", render(renderer, model, data, 265., .51, (-.030, 0., .037), tendons=True)),
                ("Thicker brow and snout", render(renderer, model, data, 119., .28, (.040, 0., .128))),
                ("FS0307 (purple) | XIAO (green)",
                 render(renderer, model, data, 27., .26, (-.084, 0., .001), cutaway=True, tendons=True)),
            )
        else:
            views = (
                ("Baby tyranno", render(renderer, model, data, 155., .46, (.009, 0., .031))),
                ("Side profile", render(renderer, model, data, 94., .46, (.003, 0., .035))),
                ("Face detail", render(renderer, model, data, 153., .23, (.058, 0., .126))),
            )
    canvas = Image.new("RGB", (WIDTH * len(views), HEIGHT + 48), "#10171d")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=24)
    for i, (label, panel) in enumerate(views):
        x = i * WIDTH
        draw.text((x + 15, 9), label, font=font, fill="#eef2f4")
        canvas.paste(panel, (x, 44))
    if design is not None and design["axes"] == 2:
        # End-on section through the widest part of a rib.
        x, y = 2 * WIDTH - 69, 112
        radius = 38
        half_depth = round(radius * design["root_extrusion_mm"] / design["root_width_mm"])
        draw.rounded_rectangle((x - 55, y - 55, x + 55, y + 55), 9, fill="#10171d", outline="#40505a")
        draw.rectangle((x - half_depth, y - radius, x + half_depth, y + radius), fill="#5e9142")
        draw.rectangle((x - radius, y - half_depth, x + radius, y + half_depth), fill="#83a94f")
        rail = round(.86 * radius)
        points = ((x - half_depth, y - rail), (x + half_depth, y + rail),
                  (x - rail, y - half_depth), (x + rail, y + half_depth))
        for (cx, cy), color in zip(points, (color for *_, pair in DRIVES for color in pair)):
            draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=tuple(round(c * 255) for c in color))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)


if __name__ == "__main__":
    main()
