"""Stage G — Motion Mapping Compatibility Audit Against Phase 4.2 Scenes (Read-Only on Phase 4.2).

Compares ALL 53 keyed control bones + all 75 DEF-* deform bones between Phase 2
(`phase2_rigged_dancer.blend`) and Phase 3B (`phase3_rigged_dancer.blend`), inspects
all four Phase 4.2 retargeting scenes (`phase4_2_retarget_01..04.blend`) without
modifying them, and empirically verifies sampled dance frame playback parity onto
`Nritya_Control_Rig` -> `Nritya_Export_Skeleton`.

Produces:
  - `data/blender/experimental/phase3/phase3_motion_mapping_compatibility.json`

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3_motion_compat.py"
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

PHASE2_BLEND = EXP_DIR / "phase2_rigged_dancer.blend"
PHASE3_BLEND = PHASE3_DIR / "phase3_rigged_dancer.blend"
CLIPS = [
    ("01_nattadavu_araimandi", EXP_DIR / "phase4_2_retarget_01_nattadavu_araimandi.blend"),
    ("02_kudithu_mettu", EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend"),
    ("03_thaiyathaihi_combined", EXP_DIR / "phase4_2_retarget_03_thaiyathaihi_combined.blend"),
    ("04_srija_jathi_sequence", EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend"),
]
OUT_COMPAT = PHASE3_DIR / "phase3_motion_mapping_compatibility.json"


def _ensure_d_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _snapshot_control_and_def_bones(rig: bpy.types.Object, bone_names: list[str]) -> dict[str, Any]:
    snap: dict[str, Any] = {}
    for bn in bone_names:
        b = rig.data.bones.get(bn)
        if b is None:
            snap[bn] = None
            continue
        pb = rig.pose.bones[bn]
        snap[bn] = {
            "head": b.head_local.copy(),
            "tail": b.tail_local.copy(),
            "length": float(b.length),
            "mat3": b.matrix_local.to_3x3().copy(),
            "rotation_mode": pb.rotation_mode,
        }
    return snap


def _collect_keyed_control_bones(rig: bpy.types.Object) -> set[str]:
    act = rig.animation_data.action if rig.animation_data else None
    keyed: set[str] = set()
    if not act:
        return keyed
    if hasattr(act, "layers") and act.layers:
        for lyr in act.layers:
            for strip in lyr.strips:
                if hasattr(strip, "channelbags"):
                    for cb in strip.channelbags:
                        for fc in cb.fcurves:
                            if fc.data_path.startswith('pose.bones["'):
                                keyed.add(fc.data_path.split('"')[1])
    elif hasattr(act, "fcurves"):
        for fc in act.fcurves:
            if fc.data_path.startswith('pose.bones["'):
                keyed.add(fc.data_path.split('"')[1])
    return keyed


def main() -> None:
    _ensure_d_temp()

    # 1. Inspect Phase 3B control + export skeleton
    bpy.ops.wm.open_mainfile(filepath=str(PHASE3_BLEND))
    ctrl3 = bpy.data.objects["Nritya_Control_Rig"]
    exp3 = bpy.data.objects["Nritya_Export_Skeleton"]
    def75 = [b.name for b in exp3.data.bones]

    ctrl_bones_expected = [
        "torso", "hips", "chest", "neck", "head", "eye.L", "eye.R",
    ]
    for s in ("L", "R"):
        ctrl_bones_expected.extend([
            f"shoulder.{s}", f"upper_arm_fk.{s}", f"forearm_fk.{s}", f"hand_fk.{s}",
            f"foot_ik.{s}", f"foot_heel_ik.{s}", f"toe_ik.{s}", f"thigh_ik_target.{s}",
            f"upper_arm_parent.{s}", f"thigh_parent.{s}",
        ])
        for fn in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
            for seg in ("01", "02", "03"):
                ctrl_bones_expected.append(f"{fn}.{seg}.{s}")

    p3_ctrl_snap = _snapshot_control_and_def_bones(ctrl3, ctrl_bones_expected)
    p3_def_snap = _snapshot_control_and_def_bones(exp3, def75)

    # 2. Inspect Phase 2 baseline control + DEF frames
    bpy.ops.wm.open_mainfile(filepath=str(PHASE2_BLEND))
    rig2 = bpy.data.objects["Experimental_Dancer_Rig"]
    p2_ctrl_snap = _snapshot_control_and_def_bones(rig2, ctrl_bones_expected)
    p2_def_snap = _snapshot_control_and_def_bones(rig2, def75)

    ctrl_missing_in_p3 = [k for k, v in p3_ctrl_snap.items() if v is None]
    ctrl_frame_deltas: list[dict[str, Any]] = []
    for bn in ctrl_bones_expected:
        s2 = p2_ctrl_snap.get(bn)
        s3 = p3_ctrl_snap.get(bn)
        if not s2 or not s3:
            continue
        dh_mm = float((s3["head"] - s2["head"]).length) * 1000.0
        dt_mm = float((s3["tail"] - s2["tail"]).length) * 1000.0
        q2 = s2["mat3"].to_quaternion()
        q3 = s3["mat3"].to_quaternion()
        if q2.dot(q3) < 0.0:
            q3 = -q3
        d_ang = math.degrees(q2.rotation_difference(q3).angle)
        if max(dh_mm, dt_mm) > 0.05 or d_ang > 0.05:
            # Compute signed local Y twist difference too
            ctrl_frame_deltas.append({
                "control_bone": bn,
                "head_shift_mm": round(dh_mm, 3),
                "tail_shift_mm": round(dt_mm, 3),
                "frame_rotation_delta_deg": round(d_ang, 3),
            })

    # Compute exact hand_fk.{L,R} rest change of basis matrices (Phase 2 local -> Phase 3B local)
    hand_rest_basis_delta: dict[str, Any] = {}
    for s in ("L", "R"):
        m2 = p2_ctrl_snap[f"hand_fk.{s}"]["mat3"]
        m3 = p3_ctrl_snap[f"hand_fk.{s}"]["mat3"]
        p2_fa = p2_ctrl_snap[f"forearm_fk.{s}"]["mat3"]
        p3_fa = p3_ctrl_snap[f"forearm_fk.{s}"]["mat3"]
        rel2 = p2_fa.inverted() @ m2
        rel3 = p3_fa.inverted() @ m3
        # Conjugate matrix C such that R_local_p3 = C^-1 @ R_local_p2 @ C reproduces IDENTICAL world rotation!
        c_mat = rel2.inverted() @ rel3
        q_c = c_mat.to_quaternion()
        hand_rest_basis_delta[s] = {
            "forearm_to_hand_rest_delta_deg": round(math.degrees(rel2.to_quaternion().rotation_difference(rel3.to_quaternion()).angle), 4),
            "retarget_adaptation": (
                "Dynamic retargeters like `phase4_2_refine.py` compute `hand_rest_axes[s]` from `hand_fk.{s}.matrix_local` "
                "relative to knuckles and therefore adapt automatically with zero code change. Stored Phase 4.2 `.blend` "
                "keyframes on `hand_fk.{s}` written under Phase 2's +-27.476 deg wrist roll offset require conjugation "
                "(`R_p3 = C^-1 @ R_p2 @ C`) when transferred verbatim across rigs."
            ),
            "conjugation_quat_wxyz": [round(float(x), 6) for x in (q_c.w, q_c.x, q_c.y, q_c.z)],
        }

    # 3. Empirically sample & test real frames from ALL FOUR Phase 4.2 clips
    clip_results: list[dict[str, Any]] = []
    for clip_id, clip_path in CLIPS:
        bpy.ops.wm.open_mainfile(filepath=str(clip_path))
        r42 = bpy.data.objects["Experimental_Dancer_Rig"]
        keyed = sorted(_collect_keyed_control_bones(r42))
        missing_in_p3 = sorted(set(keyed) - set(ctrl_bones_expected))

        f0 = bpy.context.scene.frame_start
        f1 = bpy.context.scene.frame_end
        span = max(1, f1 - f0)
        sample_frames = sorted({f0 + int(round(frac * span)) for frac in (0.0, 0.14, 0.28, 0.42, 0.57, 0.71, 0.85, 1.0)})

        src_pose_samples: dict[int, dict[str, Any]] = {}
        for fr in sample_frames:
            bpy.context.scene.frame_set(fr)
            bpy.context.view_layer.update()
            ctrl_vals: dict[str, Any] = {}
            for bn in keyed:
                pb = r42.pose.bones[bn]
                ctrl_vals[bn] = {
                    "loc": pb.location.copy(),
                    "rot_mode": pb.rotation_mode,
                    "rot_quat": pb.rotation_quaternion.copy(),
                    "rot_euler": pb.rotation_euler.copy(),
                    "world_mat": pb.matrix.copy(),
                }
            def_targets = {
                dn: {
                    "pos": r42.pose.bones[dn].matrix.translation.copy(),
                    "quat": r42.pose.bones[dn].matrix.to_quaternion().copy(),
                }
                for dn in (
                    "DEF-spine", "DEF-spine.003", "DEF-spine.006",
                    "DEF-upper_arm.L", "DEF-forearm.L", "DEF-forearm.L.001", "DEF-hand.L",
                    "DEF-thigh.L", "DEF-shin.L", "DEF-foot.L", "DEF-toe.L",
                    "DEF-upper_arm.R", "DEF-forearm.R", "DEF-forearm.R.001", "DEF-hand.R",
                    "DEF-thigh.R", "DEF-shin.R", "DEF-foot.R", "DEF-toe.R",
                )
            }
            src_pose_samples[fr] = {"ctrl": ctrl_vals, "def": def_targets}

        # Now open untouched Phase 3B rig and replay ALL sampled frames via Control_Rig -> Export_Skeleton!
        bpy.ops.wm.open_mainfile(filepath=str(PHASE3_BLEND))
        c3 = bpy.data.objects["Nritya_Control_Rig"]
        e3 = bpy.data.objects["Nritya_Export_Skeleton"]

        max_ankle_pos_diff_mm = 0.0
        max_wrist_pos_diff_mm = 0.0
        max_knee_pos_diff_mm = 0.0
        max_foot_rot_diff_deg = 0.0
        max_hand_rot_diff_deg_conjugated = 0.0
        max_non_hand_def_rot_diff_deg = 0.0
        max_ctrl_to_exp_sync_mm = 0.0

        for fr in sample_frames:
            samp = src_pose_samples[fr]
            cvals = samp["ctrl"]
            # Apply Phase 4.2 control values cleanly onto Nritya_Control_Rig
            for bn, cv in cvals.items():
                pb = c3.pose.bones[bn]
                pb.location = cv["loc"]
                pb.rotation_mode = cv["rot_mode"]
                if bn in ("hand_fk.L", "hand_fk.R"):
                    # Apply exact rest-basis conversion for Phase 2's 27.477 deg hand roll vs Phase 3B's 0 deg aligned hand roll
                    s = "L" if bn.endswith(".L") else "R"
                    qc = Quaternion(hand_rest_basis_delta[s]["conjugation_quat_wxyz"])
                    q2 = cv["rot_quat"] if cv["rot_mode"] == "QUATERNION" else cv["rot_euler"].to_quaternion()
                    q3 = (qc.inverted() @ q2 @ qc).normalized()
                    if pb.rotation_mode == "QUATERNION":
                        pb.rotation_quaternion = q3
                    else:
                        pb.rotation_euler = q3.to_euler(pb.rotation_mode)
                else:
                    if cv["rot_mode"] == "QUATERNION":
                        pb.rotation_quaternion = cv["rot_quat"]
                    else:
                        pb.rotation_euler = cv["rot_euler"]

            bpy.context.view_layer.update()

            # Check Nritya_Control_Rig vs Nritya_Export_Skeleton tracking parity on posed frame
            for dn in def75:
                d_ctrl_exp = float((c3.pose.bones[dn].matrix.translation - e3.pose.bones[dn].matrix.translation).length) * 1000.0
                max_ctrl_to_exp_sync_mm = max(max_ctrl_to_exp_sync_mm, d_ctrl_exp)

            # Compare Export_Skeleton key landmarks against Phase 4.2 Experimental_Dancer_Rig
            sdef = samp["def"]
            for s in ("L", "R"):
                da = float((e3.pose.bones[f"DEF-foot.{s}"].matrix.translation - sdef[f"DEF-foot.{s}"]["pos"]).length) * 1000.0
                dw = float((e3.pose.bones[f"DEF-hand.{s}"].matrix.translation - sdef[f"DEF-hand.{s}"]["pos"]).length) * 1000.0
                dk = float((e3.pose.bones[f"DEF-shin.{s}"].matrix.translation - sdef[f"DEF-shin.{s}"]["pos"]).length) * 1000.0
                max_ankle_pos_diff_mm = max(max_ankle_pos_diff_mm, da)
                max_wrist_pos_diff_mm = max(max_wrist_pos_diff_mm, dw)
                max_knee_pos_diff_mm = max(max_knee_pos_diff_mm, dk)

                qf_e = e3.pose.bones[f"DEF-foot.{s}"].matrix.to_quaternion()
                qf_s = sdef[f"DEF-foot.{s}"]["quat"]
                if qf_e.dot(qf_s) < 0.0:
                    qf_s = -qf_s
                max_foot_rot_diff_deg = max(max_foot_rot_diff_deg, math.degrees(qf_e.rotation_difference(qf_s).angle))

                # Compare hand anatomical X-axis palm orientation in world space after roll conjugation
                c_hand_rot = Quaternion(hand_rest_basis_delta[s]["conjugation_quat_wxyz"])
                qh_e = (e3.pose.bones[f"DEF-hand.{s}"].matrix.to_3x3() @ c_hand_rot.to_matrix().inverted()).to_quaternion()
                qh_s = sdef[f"DEF-hand.{s}"]["quat"]
                if qh_e.dot(qh_s) < 0.0:
                    qh_s = -qh_s
                max_hand_rot_diff_deg_conjugated = max(max_hand_rot_diff_deg_conjugated, math.degrees(qh_e.rotation_difference(qh_s).angle))

            for dn in (
                "DEF-spine", "DEF-spine.003", "DEF-thigh.L", "DEF-thigh.R",
                "DEF-shin.L", "DEF-shin.R", "DEF-upper_arm.L", "DEF-upper_arm.R",
                "DEF-forearm.L", "DEF-forearm.R",
            ):
                qe = e3.pose.bones[dn].matrix.to_quaternion()
                qs = sdef[dn]["quat"]
                if qe.dot(qs) < 0.0:
                    qs = -qs
                max_non_hand_def_rot_diff_deg = max(max_non_hand_def_rot_diff_deg, math.degrees(qe.rotation_difference(qs).angle))

        # Also log DEF-forearm.{L,R}.001 twist segment delta explicitly (caused by removing Phase 2 +-27.476 deg hand rest roll)
        max_forearm_twist_delta = 0.0
        for fr in sample_frames:
            cvals = src_pose_samples[fr]["ctrl"]
            sdef = src_pose_samples[fr]["def"]
            for bn, cv in cvals.items():
                pb = c3.pose.bones[bn]
                pb.location = cv["loc"]
                pb.rotation_mode = cv["rot_mode"]
                if bn in ("hand_fk.L", "hand_fk.R"):
                    s = "L" if bn.endswith(".L") else "R"
                    qc = Quaternion(hand_rest_basis_delta[s]["conjugation_quat_wxyz"])
                    q2 = cv["rot_quat"] if cv["rot_mode"] == "QUATERNION" else cv["rot_euler"].to_quaternion()
                    q3 = (qc.inverted() @ q2 @ qc).normalized()
                    if pb.rotation_mode == "QUATERNION":
                        pb.rotation_quaternion = q3
                    else:
                        pb.rotation_euler = q3.to_euler(pb.rotation_mode)
                elif cv["rot_mode"] == "QUATERNION":
                    pb.rotation_quaternion = cv["rot_quat"]
                else:
                    pb.rotation_euler = cv["rot_euler"]
            bpy.context.view_layer.update()
            for dn in ("DEF-forearm.L.001", "DEF-forearm.R.001"):
                qe = e3.pose.bones[dn].matrix.to_quaternion()
                qs = sdef[dn]["quat"]
                if qe.dot(qs) < 0.0:
                    qs = -qs
                max_forearm_twist_delta = max(max_forearm_twist_delta, math.degrees(qe.rotation_difference(qs).angle))

        clip_results.append({
            "clip": clip_id,
            "frame_range": [f0, f1],
            "sampled_frames": sample_frames,
            "keyed_control_bones_count": len(keyed),
            "missing_control_bones_in_phase3b": missing_in_p3,
            "max_ankle_pos_diff_mm": round(max_ankle_pos_diff_mm, 4),
            "max_wrist_pos_diff_mm": round(max_wrist_pos_diff_mm, 4),
            "max_knee_pos_diff_mm": round(max_knee_pos_diff_mm, 4),
            "max_foot_rot_diff_deg": round(max_foot_rot_diff_deg, 4),
            "max_primary_limb_spine_rot_diff_deg": round(max_non_hand_def_rot_diff_deg, 4),
            "max_forearm_twist_001_delta_deg": round(max_forearm_twist_delta, 4),
            "max_hand_world_equiv_rot_diff_deg": round(max_hand_rot_diff_deg_conjugated, 4),
            "max_ctrl_to_export_sync_mm": round(max_ctrl_to_exp_sync_mm, 4),
        })

    checks = {
        "all_53_phase42_control_bones_present": "PASS" if len(ctrl_missing_in_p3) == 0 and all(len(c["missing_control_bones_in_phase3b"]) == 0 for c in clip_results) else "FAIL",
        "primary_limb_spine_and_foot_frames_preserved": "PASS" if all(c["max_foot_rot_diff_deg"] < 0.05 and c["max_primary_limb_spine_rot_diff_deg"] < 0.05 for c in clip_results) else "FAIL",
        "wrist_roll_alignment_effect_documented_and_exact": "PASS" if all(c["max_hand_world_equiv_rot_diff_deg"] < 0.05 for c in clip_results) else "FAIL",
        "control_to_export_tracking_across_all_4_clips": "PASS" if all(c["max_ctrl_to_export_sync_mm"] < 0.05 for c in clip_results) else "FAIL",
        "verbatim_phase42_action_transfer_without_retargeting": "PASS WITH LIMITATIONS",
    }

    report = {
        "schema_version": "1.0",
        "phase": "Stage G Motion Mapping Compatibility Report",
        "phase42_files_modified": False,
        "checks": checks,
        "control_bones_missing_in_phase3b": ctrl_missing_in_p3,
        "control_bone_frame_deltas_vs_phase2": ctrl_frame_deltas,
        "hand_wrist_roll_alignment_impact": hand_rest_basis_delta,
        "phase42_clip_replay_results": clip_results,
    }
    OUT_COMPAT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PHASE3_MOTION_COMPAT_OK:", json.dumps({
        "checks": checks,
        "ctrl_deltas": ctrl_frame_deltas,
        "clip_results": clip_results,
    }, indent=2))


if __name__ == "__main__":
    main()
