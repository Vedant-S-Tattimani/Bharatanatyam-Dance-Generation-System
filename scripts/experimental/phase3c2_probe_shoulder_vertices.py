"""Probe exact LBS vs PSD contributions on top shoulder edges & deltoid ledge."""
from __future__ import annotations

import json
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
eidx = np.array([[e.vertices[0], e.vertices[1]] for e in body.data.edges], dtype=np.int64)
rlens = np.linalg.norm(rest[eidx[:, 1]] - rest[eidx[:, 0]], axis=1)
vg_names = {g.index: g.name for g in body.vertex_groups}


def eval_ratios(deg: float, with_psd: bool) -> np.ndarray:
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
    coords = np.empty((n_verts, 3), dtype=np.float64)
    m.vertices.foreach_get("co", coords.ravel())
    be.to_mesh_clear()
    mw = np.array(body.matrix_world, dtype=np.float64)
    w = (mw[:3, :3] @ coords.T).T + mw[:3, 3]
    return np.linalg.norm(w[eidx[:, 1]] - w[eidx[:, 0]], axis=1) / np.maximum(rlens, 1e-8), w


for deg in (140.0, 160.0):
    r_no, w_no = eval_ratios(deg, False)
    r_psd, w_psd = eval_ratios(deg, True)
    rest_mid = 0.5 * (rest[eidx[:, 0]] + rest[eidx[:, 1]])
    roi = (rest_mid[:, 0] >= 0.04) & (rest_mid[:, 2] >= 1.02) & (rest_mid[:, 2] <= 1.44)
    idx_roi = np.flatnonzero(roi)
    print(f"=== DEG={deg} | NO_PSD max={r_no[roi].max():.4f} | WITH_PSD max={r_psd[roi].max():.4f} ===")
    for rank_i, ei in enumerate(idx_roi[np.argsort(-r_psd[idx_roi])[:6]]):
        v0, v1 = int(eidx[ei, 0]), int(eidx[ei, 1])
        w0 = {vg_names[g.group]: round(g.weight, 3) for g in body.data.vertices[v0].groups if g.weight > 0.01}
        w1 = {vg_names[g.group]: round(g.weight, 3) for g in body.data.vertices[v1].groups if g.weight > 0.01}
        d0 = np.round(delta_L[v0] * 1000.0, 2).tolist()
        d1 = np.round(delta_L[v1] * 1000.0, 2).tolist()
        print(
            f"  #{rank_i+1} edge={ei} r_no={r_no[ei]:.4f} r_psd={r_psd[ei]:.4f} "
            f"rest0={np.round(rest[v0],4).tolist()} rest1={np.round(rest[v1],4).tolist()} "
            f"psd0_mm={d0} psd1_mm={d1} w0={w0} w1={w1}"
        )
    # Also find vertices near the superior deltoid kink (def_w around x=0.22..0.28, z=1.32..1.44)
    print(f"  -- No-PSD worst 3 edges in ROI --")
    for rank_i, ei in enumerate(idx_roi[np.argsort(-r_no[idx_roi])[:3]]):
        v0, v1 = int(eidx[ei, 0]), int(eidx[ei, 1])
        print(
            f"  LBS#{rank_i+1} edge={ei} r_no={r_no[ei]:.4f} r_psd={r_psd[ei]:.4f} "
            f"rest_mid={np.round(rest_mid[ei],4).tolist()} psd0_mm={np.round(delta_L[v0]*1000,2).tolist()}"
        )

