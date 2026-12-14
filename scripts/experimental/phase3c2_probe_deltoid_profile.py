"""Locate exact vertices creating the visible deltoid ledge/step at 140/160 deg elevation."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_pose_tests import _aim_fk, _reset_rig
from phase3c1_psd_math import apply_axilla_psd_keys

ROOT = Path(__file__).resolve().parents[2]
IN_DANCER = ROOT / "data" / "blender" / "experimental" / "phase3c1" / "phase3c1_dancer.blend"

bpy.ops.wm.open_mainfile(filepath=str(IN_DANCER))
ctrl = bpy.data.objects["Nritya_Control_Rig"]
exp = bpy.data.objects["Nritya_Export_Skeleton"]
body = bpy.data.objects["HumanBody_Production"]
sk = body.data.shape_keys

n_verts = len(body.data.vertices)
rest = np.empty((n_verts, 3), dtype=np.float64)
body.data.vertices.foreach_get("co", rest.ravel())
psd_L = np.empty((n_verts, 3), dtype=np.float64)
sk.key_blocks["PSD_Axilla_Abduct_L"].data.foreach_get("co", psd_L.ravel())
delta_L = psd_L - rest
vg_names = {g.index: g.name for g in body.vertex_groups}


def eval_pose(deg: float, with_psd: bool) -> np.ndarray:
    _reset_rig(ctrl)
    sh_deg = max(0.0, (deg - 48.0) * 0.25)
    for s, sx in (("L", 1.0), ("R", -1.0)):
        pb_sh = ctrl.pose.bones[f"shoulder.{s}"]
        pb_sh.rotation_mode = "XYZ"
        pb_sh.rotation_euler = (math.radians(sh_deg), 0.0, 0.0)
        bpy.context.view_layer.update()
        rad = math.radians(deg)
        _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((sx * math.sin(rad), -0.03, -math.cos(rad))).normalized(), twist_deg=0.0)
    if with_psd:
        apply_axilla_psd_keys(body, exp)
    else:
        for kb in sk.key_blocks:
            if kb.name != "Basis":
                kb.value = 0.0
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    be = body.evaluated_get(deps)
    m = be.to_mesh()
    c = np.empty((n_verts, 3), dtype=np.float64)
    m.vertices.foreach_get("co", c.ravel())
    be.to_mesh_clear()
    return c


w_no = eval_pose(140.0, False)
w_psd = eval_pose(140.0, True)

# Check superior silhouette along left upper arm (`x in [0.12, 0.35], |y| < 0.06, z > 1.28`)
print("=== Superior left shoulder->arm profile sorted by deformed X (x=0.10..0.34, |def_y|<0.03, def_z>1.28) ===")
sel = np.flatnonzero((w_psd[:, 0] >= 0.08) & (w_psd[:, 0] <= 0.34) & (np.abs(w_psd[:, 1]) <= 0.035) & (w_psd[:, 2] >= 1.28))
sel = sel[np.argsort(w_psd[sel, 0])]
# Bin every 1.5cm in X and print highest-Z vertex per bin!
for b in np.arange(0.08, 0.33, 0.015):
    sub = sel[(w_psd[sel, 0] >= b) & (w_psd[sel, 0] < b + 0.015)]
    if sub.size == 0:
        continue
    vi = int(sub[np.argmax(w_psd[sub, 2])])
    wts = {vg_names[g.group]: round(g.weight, 3) for g in body.data.vertices[vi].groups if g.weight > 0.02}
    print(
        f"  x~{b:.3f}: vi={vi:5d} def_psd={np.round(w_psd[vi],4).tolist()} def_no={np.round(w_no[vi],4).tolist()} "
        f"rest={np.round(rest[vi],4).tolist()} psd_mm={np.round(delta_L[vi]*1000,2).tolist()} w={wts}"
    )

# Also check inferior axilla silhouette (`def_x in [0.10, 0.30], |def_y|<0.04, def_z in [1.14, 1.32]`)
print("=== Inferior left axilla silhouette (min def_z per x bin) ===")
sel_lo = np.flatnonzero((w_psd[:, 0] >= 0.10) & (w_psd[:, 0] <= 0.30) & (np.abs(w_psd[:, 1]) <= 0.04) & (w_psd[:, 2] >= 1.12) & (w_psd[:, 2] <= 1.35))
for b in np.arange(0.10, 0.29, 0.015):
    sub = sel_lo[(w_psd[sel_lo, 0] >= b) & (w_psd[sel_lo, 0] < b + 0.015)]
    if sub.size == 0:
        continue
    vi = int(sub[np.argmin(w_psd[sub, 2])])
    wts = {vg_names[g.group]: round(g.weight, 3) for g in body.data.vertices[vi].groups if g.weight > 0.02}
    print(
        f"  x~{b:.3f}: vi={vi:5d} def_psd={np.round(w_psd[vi],4).tolist()} def_no={np.round(w_no[vi],4).tolist()} "
        f"rest={np.round(rest[vi],4).tolist()} psd_mm={np.round(delta_L[vi]*1000,2).tolist()} w={wts}"
    )

