"""Phase 3C.1 Axilla Topology & LBS Weight Gradient Inspector (Read-Only)."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_pose_library import build_pose_specs  # noqa: E402
from phase3_pose_tests import _compute_hand_rest_axes, _reset_rig  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PHASE3_DIR = ROOT / "data" / "blender" / "experimental" / "phase3"
PHASE3C1_DIR = ROOT / "data" / "blender" / "experimental" / "phase3c1"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

bpy.ops.wm.open_mainfile(filepath=str(PHASE3_DIR / "phase3_skinned_dancer.blend"))
ctrl = bpy.data.objects["Nritya_Control_Rig"]
exp = bpy.data.objects["Nritya_Export_Skeleton"]
body = bpy.data.objects["HumanBody_Production"]
hand_axes = _compute_hand_rest_axes(ctrl)
specs = {pid: fn for pid, _, fn, _, _ in build_pose_specs(ctrl, exp, hand_axes)}

# Inspect all vertices within 45 mm of worst axilla edge midpoint [0.1431, 0.0142, 1.2286]
gmap = {g.index: g.name for g in body.vertex_groups}
focus_center = Vector((0.1431, 0.0142, 1.2286))
rest_coords = {v.index: v.co.copy() for v in body.data.vertices}
patch_verts = [vi for vi, co in rest_coords.items() if (co - focus_center).length <= 0.045]

# Measure deformed edge stats for all edges inside this patch at U01, U02, U03, U04
_reset_rig(ctrl)
specs["U04_arm_elev_140"]()
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
eb = body.evaluated_get(deps)
def_coords_u04 = {v.index: v.co.copy() for v in eb.data.vertices}

patch_set = set(patch_verts)
edge_rows = []
for e in body.data.edges:
    a, b = int(e.vertices[0]), int(e.vertices[1])
    if a in patch_set and b in patch_set:
        r0 = rest_coords[a]
        r1 = rest_coords[b]
        rl = (r1 - r0).length
        cl = (def_coords_u04[b] - def_coords_u04[a]).length
        rat = cl / max(rl, 1e-8)
        if rat >= 2.2 or rat <= 0.65:
            wa = {gmap[g.group]: round(g.weight, 3) for g in body.data.vertices[a].groups if g.weight > 1e-3}
            wb = {gmap[g.group]: round(g.weight, 3) for g in body.data.vertices[b].groups if g.weight > 1e-3}
            edge_rows.append({
                "e": int(e.index), "v": [a, b], "rl_mm": round(rl * 1000, 2), "cl_mm": round(cl * 1000, 2),
                "rat": round(rat, 3),
                "ra": [round(x, 4) for x in r0], "rb": [round(x, 4) for x in r1],
                "da": [round(x, 4) for x in def_coords_u04[a]], "db": [round(x, 4) for x in def_coords_u04[b]],
                "wa": wa, "wb": wb,
            })

edge_rows.sort(key=lambda r: -r["rat"])
print("PATCH_VERTS:", len(patch_verts), "| EXTREME_EDGES:", len(edge_rows))
print("TOP_STRETCHED:")
for r in edge_rows[:8]:
    print(" ", r)
print("TOP_COMPRESSED:")
for r in edge_rows[-6:]:
    print(" ", r)

