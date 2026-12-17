"""Replay diagnostic final poses in nominal CPU MuJoCo to inspect geometry.

This is a geometric contact/limit probe, not a BAM dynamics replay or force test.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import mjlab.tasks  # noqa: F401 -- avoid plugin import cycles
from mjlab_microduck.robot.microduck_constants import get_standup_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics", type=Path)
    args = parser.parse_args()
    spec = get_standup_spec()
    spec.worldbody.add_geom(name="diagnostic_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[0, 0, .1])
    model = spec.compile()
    data = mujoco.MjData(model)
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "diagnostic_floor")
    results = {}
    for pose in ("standing", "sitting", "face_down", "face_up"):
        states = np.load(args.diagnostics / f"{pose}_states.npz")["final_qpos"]
        assert states.shape[1] == model.nq
        contacts, limits = {}, {}
        for qpos in states:
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            touching = set()
            for contact in data.contact:
                if contact.dist > .001 or floor not in contact.geom:
                    continue
                geom = int(contact.geom[1] if contact.geom[0] == floor else contact.geom[0])
                body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom]))
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
                touching.add(f"{body}/{name or 'geom_' + str(geom)}")
            for name in touching:
                contacts[name] = contacts.get(name, 0) + 1
            for j in range(model.njnt):
                if not model.jnt_limited[j]:
                    continue
                lo, hi = model.jnt_range[j]
                pos = qpos[model.jnt_qposadr[j]]
                if min(pos - lo, hi - pos) < .05 * (hi - lo):
                    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                    limits[name] = limits.get(name, 0) + 1
        results[pose] = {"trials": len(states), "near_floor_contact_counts": contacts,
                         "joint_near_limit_counts": limits}
        print(pose, json.dumps(results[pose]), flush=True)
    output = args.diagnostics / "geometry_probe.json"
    output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
