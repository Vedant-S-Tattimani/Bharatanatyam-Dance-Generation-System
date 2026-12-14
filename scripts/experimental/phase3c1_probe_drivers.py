"""Verify exact glTF-safe & --factory-startup-safe built-in Driver signals for Axillary Abduction & Adduction."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_motion_regression import _apply_frame_pose, _compute_hand_conjugation_quats, _sample_phase42_clip  # noqa: E402
from phase3_pose_library import build_pose_specs  # noqa: E402
from phase3_pose_tests import _compute_hand_rest_axes, _reset_rig  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"

hand_q_conj = _compute_hand_conjugation_quats()
bpy.ops.wm.open_mainfile(filepath=str(PHASE3_DIR / "phase3_skinned_dancer.blend"))
ctrl = bpy.data.objects["Nritya_Control_Rig"]
exp = bpy.data.objects["Nritya_Export_Skeleton"]
hand_axes = _compute_hand_rest_axes(ctrl)
specs = {pid: fn for pid, _, fn, _, _ in build_pose_specs(ctrl, exp, hand_axes)}

# Compute local space coords of DEF-upper_arm.L tail (elbow) transformed into DEF-spine.003 bone local space!
# This is pure anatomical thoracic-relative humeral direction, invariant to global hip/torso yaw or pitch!
sp3_rest = exp.data.bones["DEF-spine.003"].matrix_local.copy()
def_ua_in_sp3_rest = (exp.pose.bones["DEF-spine.003"].matrix.inverted() @ exp.pose.bones["DEF-upper_arm.L"].tail).normalized()

def _measure_humeral_thorax_frame(side: str) -> dict[str, float]:
    pb_sp3 = exp.pose.bones["DEF-spine.003"]
    pb_ua = exp.pose.bones[f"DEF-upper_arm.{side}"]
    # Elbow (tail of upper_arm.001) expressed in DEF-spine.003 bone space (where +Y = up spine, -Z = forward chest, +X = right or left)
    pb_ua1 = exp.pose.bones[f"DEF-upper_arm.{side}.001"]
    el_local = (pb_sp3.matrix.inverted() @ pb_ua1.tail) - (pb_sp3.matrix.inverted() @ pb_ua.head)
    d = el_local.normalized()
    sx = 1.0 if side == "L" else -1.0
    # In DEF-spine.003 bone frame, let's see which axes map to (+Up, +Lateral, +Anterior)
    return {
        "dx": round(float(d.x), 3),
        "dy": round(float(d.y), 3),
        "dz": round(float(d.z), 3),
        "abduct_deg_from_rest": round(math.degrees((pb_ua.tail - pb_ua.head).normalized().angle((pb_sp3.matrix.to_3x3() @ Vector((0, -1, 0))).normalized())), 1),
    }

print("DEF-spine.003 local axes in world:", [list(round(float(v), 3) for v in exp.data.bones["DEF-spine.003"].matrix_local.col[i][:3]) for i in range(3)])
for pid in ("U01_neutral_apose", "U02_arm_elev_90", "U03_arm_elev_120", "U04_arm_elev_140", "U05_elbow_flexion", "U09_pataka_arm"):
    _reset_rig(ctrl)
    specs[pid]()
    bpy.context.view_layer.update()
    print(pid, _measure_humeral_thorax_frame("L"))

# Also sample srija f086 and kudithu f148!
for cid, fnum in (("04_srija_jathi_sequence", 86), ("02_kudithu_mettu", 148)):
    s_frames = _sample_phase42_clip(EXP_DIR / f"phase4_2_retarget_{cid}.blend")
    bpy.ops.wm.open_mainfile(filepath=str(PHASE3_DIR / "phase3_skinned_dancer.blend"))
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]
    for s in ("L", "R"):
        ap = ctrl.pose.bones.get(f"upper_arm_parent.{s}")
        if ap: ap["IK_FK"] = 1.0
    _apply_frame_pose(ctrl, s_frames[fnum]["ctrl"], hand_q_conj)
    bpy.context.view_layer.update()
    print(cid, f"f{fnum}", "L:", _measure_humeral_thorax_frame("L"), "R:", _measure_humeral_thorax_frame("R"))

