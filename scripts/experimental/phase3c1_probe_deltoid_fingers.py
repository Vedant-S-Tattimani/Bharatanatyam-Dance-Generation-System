"""Probe (1) superior deltoid/shoulder compression at U04 140 deg and (2) exact Pataka/Tripataka finger Euler tests."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_pose_library import build_pose_specs  # noqa: E402
from phase3_pose_tests import _compute_hand_rest_axes, _curl_finger, _reset_rig  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
bpy.ops.wm.open_mainfile(filepath=str(ROOT / "data/blender/experimental/phase3/phase3_skinned_dancer.blend"))
ctrl = bpy.data.objects["Nritya_Control_Rig"]
exp = bpy.data.objects["Nritya_Export_Skeleton"]
body = bpy.data.objects["HumanBody_Production"]
hand_axes = _compute_hand_rest_axes(ctrl)
specs = {pid: fn for pid, _, fn, _, _ in build_pose_specs(ctrl, exp, hand_axes)}

# 1. Whole shoulder region compression & stretch in U04
rest_v = np.array([[v.co.x, v.co.y, v.co.z] for v in body.data.vertices], dtype=np.float64)
eidx = np.array([[e.vertices[0], e.vertices[1]] for e in body.data.edges], dtype=np.int64)
rl = np.linalg.norm(rest_v[eidx[:, 1]] - rest_v[eidx[:, 0]], axis=1)
_reset_rig(ctrl)
specs["U04_arm_elev_140"]()
bpy.context.view_layer.update()
eb = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
dv = np.array([[v.co.x, v.co.y, v.co.z] for v in eb.data.vertices], dtype=np.float64)
rat = np.linalg.norm(dv[eidx[:, 1]] - dv[eidx[:, 0]], axis=1) / np.maximum(rl, 1e-8)

sh_mask = (rest_v[eidx[:, 0], 2] >= 1.12) & (rest_v[eidx[:, 0], 0] >= 0.08) & (rest_v[eidx[:, 0], 0] <= 0.25)
sh_idx = np.flatnonzero(sh_mask)
comp_order = sh_idx[np.argsort(rat[sh_idx])[:6]]
print("U04_SHOULDER_MIN_COMP:", [
    {"ratio": round(float(rat[i]), 3), "mid": [round(float(x), 4) for x in 0.5 * (rest_v[eidx[i, 0]] + rest_v[eidx[i, 1]])]}
    for i in comp_order
])

# 2. Test finger curl/splay grids for Pataka & Tripataka BVH overlap on L hand
fv = [set(p.vertices) for p in body.data.polygons]
lhand_faces = set(i for i, p in enumerate(body.data.polygons) if p.center.x >= 0.36)

def _lhand_ov() -> tuple[int, int]:
    bpy.context.view_layer.update()
    eb2 = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    bm = bmesh.new()
    bm.from_mesh(eb2.data)
    bm.faces.ensure_lookup_table()
    fc = [f.calc_center_median() for f in bm.faces]
    fn = [f.normal for f in bm.faces]
    bvh = BVHTree.FromBMesh(bm)
    n03, n15 = 0, 0
    for f1, f2 in bvh.overlap(bvh):
        if f1 < f2 and not (fv[f1] & fv[f2]) and (f1 in lhand_faces and f2 in lhand_faces):
            diff = fc[f2] - fc[f1]
            d = max(abs(float(diff.dot(fn[f1]))), abs(float(diff.dot(fn[f2])))) * 1000.0
            if d >= 0.30:
                n03 += 1
            if d >= 1.50:
                n15 += 1
    bm.free()
    return n03, n15

print("--- PATAKA THUMB TESTS (X1, X2, X3, Z1) ---")
for t_cfg in (
    (30.0, 16.0, 8.0, -6.0),
    (0.0, 0.0, 0.0, 0.0),
    (12.0, 8.0, 4.0, 6.0),
    (10.0, 8.0, 4.0, 14.0),
    (16.0, 10.0, 6.0, 18.0),
    (-10.0, 8.0, 6.0, 14.0),
    (20.0, 12.0, 6.0, 22.0),
):
    _reset_rig(ctrl)
    specs["U09_pataka_arm"]()
    _curl_finger(ctrl, "thumb", "L", t_cfg[:3], splay_deg=t_cfg[3])
    print(" thumb", t_cfg, "-> L_hand_ov(>0.3mm, >1.5mm):", _lhand_ov())

print("--- TRIPATAKA RING TESTS (R1, R2, R3, Z1) with thumb=(16,10,6,18) ---")
for r_cfg in (
    (78.0, 82.0, 48.0, 0.0),
    (68.0, 72.0, 35.0, 0.0),
    (58.0, 68.0, 28.0, 0.0),
    (52.0, 62.0, 25.0, 0.0),
    (45.0, 70.0, 25.0, 0.0),
):
    _reset_rig(ctrl)
    specs["U09_pataka_arm"]()
    _curl_finger(ctrl, "thumb", "L", (16.0, 10.0, 6.0), splay_deg=18.0)
    _curl_finger(ctrl, "f_ring", "L", r_cfg[:3], splay_deg=r_cfg[3])
    print(" ring", r_cfg, "-> L_hand_ov(>0.3mm, >1.5mm):", _lhand_ov())

