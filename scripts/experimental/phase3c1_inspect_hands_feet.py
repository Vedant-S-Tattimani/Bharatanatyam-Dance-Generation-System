"""Phase 3C.1 Step 0b — Forensic Hand Bone Axes & Axilla Weight Topology Inspection."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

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

# 1. Exact local X/Y/Z axes of left hand & finger chains in Nritya_Control_Rig
hand_bones_info = {}
for fn in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
    for seg in ("01", "02", "03"):
        bn = f"{fn}.{seg}.L"
        b = ctrl.data.bones[bn]
        m = b.matrix_local.to_3x3()
        hand_bones_info[bn] = {
            "head": [round(float(x), 4) for x in b.head_local],
            "tail": [round(float(x), 4) for x in b.tail_local],
            "X_world": [round(float(x), 3) for x in m.col[0].normalized()],
            "Y_world": [round(float(x), 3) for x in m.col[1].normalized()],
            "Z_world": [round(float(x), 3) for x in m.col[2].normalized()],
        }

# 2. Dominant bone group of every overlapping face in U09 & U10
gname_by_idx = {g.index: g.name for g in body.vertex_groups}
face_dom_bone = []
for f in body.data.polygons:
    wsum: dict[str, float] = {}
    for vi in f.vertices:
        for ge in body.data.vertices[vi].groups:
            bn = gname_by_idx[ge.group]
            wsum[bn] = wsum.get(bn, 0.0) + ge.weight
    face_dom_bone.append(max(wsum.items(), key=lambda kv: kv[1])[0] if wsum else "NONE")

specs = {pid: fn for pid, _, fn, _, _ in build_pose_specs(ctrl, exp, hand_axes)}
pose_face_ov = {}
for pid in ("U09_pataka_arm", "U10_tripataka_arm"):
    _reset_rig(ctrl)
    specs[pid]()
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    eb = body.evaluated_get(deps)
    bm = bmesh.new()
    bm.from_mesh(eb.data)
    bm.faces.ensure_lookup_table()
    fv = [set(v.index for v in f.verts) for f in bm.faces]
    fc = [f.calc_center_median() for f in bm.faces]
    fn = [f.normal for f in bm.faces]
    bvh = BVHTree.FromBMesh(bm)
    counts: dict[str, int] = {}
    samples = []
    for f1, f2 in bvh.overlap(bvh):
        if f1 >= f2 or (fv[f1] & fv[f2]):
            continue
        diff = fc[f2] - fc[f1]
        d_mm = max(abs(float(diff.dot(fn[f1]))), abs(float(diff.dot(fn[f2])))) * 1000.0
        if d_mm < 0.30:
            continue
        b1, b2 = face_dom_bone[f1], face_dom_bone[f2]
        if b1.endswith(".R") or b2.endswith(".R"):
            continue  # only inspect L side for clarity (mirror identical)
        key = " | ".join(sorted((b1, b2)))
        counts[key] = counts.get(key, 0) + 1
        if d_mm >= 1.2 and len(samples) < 12:
            samples.append({"pair": [b1, b2], "f": [f1, f2], "depth_mm": round(d_mm, 3)})
    bm.free()
    pose_face_ov[pid] = {
        "L_total_ge_0_30mm": sum(counts.values()),
        "L_top_bone_pairs": sorted(counts.items(), key=lambda kv: -kv[1])[:12],
        "L_samples_ge_1_2mm": samples,
    }

out = {"hand_bones_L": hand_bones_info, "pose_face_ov": pose_face_ov}
(PHASE3C1_DIR / "phase3c1_hand_axes_forensics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(pose_face_ov, indent=2))
print("THUMB_01_L:", hand_bones_info["thumb.01.L"])
print("INDEX_01_L:", hand_bones_info["f_index.01.L"])
print("RING_01_L:", hand_bones_info["f_ring.01.L"])

