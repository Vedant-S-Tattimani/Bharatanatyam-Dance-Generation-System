"""Phase 4 Experimental Bharatanatyam Motion-to-Rigify Retargeting Pipeline.

Runs inside Blender 5.3.0 headless Python against `phase2_rigged_dancer.blend`
(leaving Phase 1/Phase 2 artifacts and all production files completely untouched).

Consumes documented intermediate mocap clips produced by `phase4_motion_capture.py`
(`data/blender/experimental/mocap/<clip_id>.json`) and retargets continuous
sequences onto `Experimental_Dancer_Rig` (Rigify) with:
  1. Strict manifest verification (`bone_mapping_manifest.json`, 75 DEF-* bones).
  2. Elapsed-time (`dt_s`) exponential & SLERP filtering (framerate-independent).
  3. Separated root translation (`torso`) with leg-reach guard against knee snap.
  4. Hysteretic world-locked stance pinning on `foot_ik.{L,R}` to eliminate stance skating,
     plus ball/heel raise articulation (`foot_heel_ik`, `toe_ik`) for Kudithu Mettu & steps.
  5. Anatomical outward knee pole tracking (`thigh_ik_target.{L,R}`).
  6. Spine/neck/head FK retargeting (`hips`, `chest`, `neck`, `head`) + `eye.{L,R}` Drishti.
  7. Scapular + FK arm chord & forearm pronation-twist sharing (`shoulder`, `upper_arm_fk`,
     `forearm_fk`) with monocular depth smoothing.
  8. Continuous orthogonal palm-frame orientation (`hand_fk`) + clamped finger phalanx flexion
     (graceful neutral Pataka hold when hand detections drop out).

Usage:
    D:\\blender\\blender.exe -b "D:\\dance clone\\data\\blender\\experimental\\phase2_rigged_dancer.blend" ^
      --factory-startup --python-exit-code 1 -P "scripts/experimental/phase4_retarget.py" -- [--clip <clip_id>]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
MOCAP_DIR = EXP_DIR / "mocap"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"
RIGGED_BLEND = EXP_DIR / "phase2_rigged_dancer.blend"
MANIFEST_PATH = EXP_DIR / "bone_mapping_manifest.json"

# MediaPipe 33 Pose landmark indices used cleanly by anatomical role
MP_NOSE = 0
MP_L_EYE = 2
MP_R_EYE = 5
MP_L_EAR = 7
MP_R_EAR = 8
MP_L_SH = 11
MP_R_SH = 12
MP_L_EL = 13
MP_R_EL = 14
MP_L_WR = 15
MP_R_WR = 16
MP_L_PK = 17
MP_R_PK = 18
MP_L_IX = 19
MP_R_IX = 20
MP_L_HP = 23
MP_R_HP = 24
MP_L_KN = 25
MP_R_KN = 26
MP_L_AN = 27
MP_R_AN = 28
MP_L_HEEL = 29
MP_R_HEEL = 30
MP_L_FOOT = 31
MP_R_FOOT = 32


def _ensure_d_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _alpha(dt_s: float, tau_s: float) -> float:
    """Framerate-independent exponential smoothing factor from elapsed seconds."""
    if tau_s <= 1e-5:
        return 1.0
    return 1.0 - math.exp(-max(1e-4, dt_s) / tau_s)


def _exp_smooth_vec(prev: Vector | None, curr: Vector, dt_s: float, tau_s: float) -> Vector:
    if prev is None:
        return curr.copy()
    return prev.lerp(curr, _alpha(dt_s, tau_s))


def _exp_smooth_scalar(prev: float | None, curr: float, dt_s: float, tau_s: float) -> float:
    if prev is None:
        return curr
    a = _alpha(dt_s, tau_s)
    return prev + (curr - prev) * a


def _exp_smooth_quat(prev: Quaternion | None, curr: Quaternion, dt_s: float, tau_s: float) -> Quaternion:
    q = curr.normalized()
    if prev is None:
        return q
    if prev.dot(q) < 0.0:
        q = -q
    return prev.slerp(q, _alpha(dt_s, tau_s)).normalized()


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _safe_norm(v: Vector, fallback: Vector) -> Vector:
    n = v.length
    if n < 1e-6:
        return fallback.normalized()
    return v / n


def _basis_from_fwd_lat(fwd: Vector, lat: Vector) -> Matrix:
    """Build deterministic right-handed 3x3 world rotation basis (cols: X_lat, Y_fwd, Z_palm)."""
    y = _safe_norm(fwd, Vector((0.0, -1.0, 0.0)))
    x_proj = lat - y * lat.dot(y)
    if x_proj.length < 1e-5:
        ref = Vector((0.0, 0.0, 1.0)) if abs(y.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        x_proj = ref.cross(y)
    x = x_proj.normalized()
    z = y.cross(x).normalized()
    # Re-orthogonalize X = Z x Y -> det = +1
    x = z.cross(y).normalized()
    return Matrix((x, y, z)).transposed()


def _reset_and_configure_rig(rig_obj: bpy.types.Object) -> None:
    """Reset Rigify controls cleanly without touching internal constraints."""
    for pb in rig_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        if pb.rotation_mode == "QUATERNION":
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        else:
            pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)

    for s in ("L", "R"):
        arm_p = rig_obj.pose.bones[f"upper_arm_parent.{s}"]
        arm_p["IK_FK"] = 1.0  # FK arms preserve upper/forearm bend plane cleanly
        arm_p["IK_Stretch"] = 0.0
        arm_p["FK_limb_follow"] = 0.0
        leg_p = rig_obj.pose.bones[f"thigh_parent.{s}"]
        leg_p["IK_FK"] = 0.0  # IK legs enable strict floor-pinned stance
        leg_p["IK_Stretch"] = 0.0
        leg_p["IK_parent"] = 0
        leg_p["pole_vector"] = True  # Activate Rigify knee pole control (thigh_ik_target)
        leg_p["pole_parent"] = 0  # Keep pole targets strictly in world/root space


def _move_bone_world(rig_obj: bpy.types.Object, bone_name: str, delta_world: Vector) -> None:
    pb = rig_obj.pose.bones[bone_name]
    b_rest = pb.bone.matrix_local.to_3x3()
    if pb.parent:
        p_pose = pb.parent.matrix.to_3x3()
        pb.location = p_pose.inverted() @ delta_world
    else:
        pb.location = b_rest.inverted() @ delta_world


def _rotate_bone_world(rig_obj: bpy.types.Object, bone_name: str, world_rot_3x3: Matrix) -> None:
    pb = rig_obj.pose.bones[bone_name]
    prev_mode = pb.rotation_mode
    pb.rotation_mode = "QUATERNION"
    rest_world = pb.bone.matrix_local.to_3x3()
    desired_world = world_rot_3x3 @ rest_world
    if pb.parent:
        p_pose = pb.parent.matrix.to_3x3()
        p_rest = pb.parent.bone.matrix_local.to_3x3()
        local_rest = p_rest.inverted() @ rest_world
        local_rot = (p_pose @ local_rest).inverted() @ desired_world
    else:
        local_rot = rest_world.inverted() @ desired_world
    pb.rotation_quaternion = local_rot.to_quaternion()
    if prev_mode != "QUATERNION":
        e = pb.rotation_quaternion.to_euler(prev_mode)
        pb.rotation_mode = prev_mode
        pb.rotation_euler = e


def _aim_fk_bone_world(
    rig_obj: bpy.types.Object,
    bone_name: str,
    target_dir_world: Vector,
    twist_deg: float = 0.0,
    align_x_hint: Vector | None = None,
) -> None:
    """Orient FK bone +Y along `target_dir_world` with optional hinge-axis or twist alignment."""
    pb = rig_obj.pose.bones[bone_name]
    prev_mode = pb.rotation_mode
    pb.rotation_mode = "QUATERNION"

    rest_mat = pb.bone.matrix_local.to_3x3()
    rest_y = (rest_mat @ Vector((0.0, 1.0, 0.0))).normalized()
    tgt = _safe_norm(target_dir_world, rest_y)
    delta = rest_y.rotation_difference(tgt)

    if align_x_hint is not None and align_x_hint.length > 1e-4:
        proj_hint = (align_x_hint - tgt * align_x_hint.dot(tgt))
        if proj_hint.length > 1e-4:
            proj_hint.normalize()
            cur_x = (delta.to_matrix() @ rest_mat @ Vector((1.0, 0.0, 0.0))).normalized()
            cur_x = (cur_x - tgt * cur_x.dot(tgt)).normalized()
            ang_roll = cur_x.angle(proj_hint, 0.0)
            sign = 1.0 if cur_x.cross(proj_hint).dot(tgt) >= 0.0 else -1.0
            roll_deg = _clamp(sign * math.degrees(ang_roll), -55.0, 55.0)
            delta = Quaternion(tgt, math.radians(roll_deg)) @ delta

    if abs(twist_deg) > 1e-4:
        delta = Quaternion(tgt, math.radians(twist_deg)) @ delta

    desired_world = delta.to_matrix() @ rest_mat
    if pb.parent:
        p_pose = pb.parent.matrix.to_3x3()
        p_rest = pb.parent.bone.matrix_local.to_3x3()
        local_rest = p_rest.inverted() @ rest_mat
        local_rot = (p_pose @ local_rest).inverted() @ desired_world
    else:
        local_rot = rest_mat.inverted() @ desired_world
    pb.rotation_quaternion = local_rot.to_quaternion()
    if prev_mode != "QUATERNION":
        e = pb.rotation_quaternion.to_euler(prev_mode)
        pb.rotation_mode = prev_mode
        pb.rotation_euler = e


def _clamp_angle_wrt_parent(rig_obj: bpy.types.Object, bone_name: str, max_deg: float) -> None:
    """Keep a child bone rotation within `max_deg` of its rest alignment relative to parent."""
    pb = rig_obj.pose.bones[bone_name]
    prev_mode = pb.rotation_mode
    pb.rotation_mode = "QUATERNION"
    q = pb.rotation_quaternion.normalized()
    ang = math.degrees(q.angle)
    if ang > max_deg:
        q = Quaternion(q.axis, math.radians(max_deg))
        pb.rotation_quaternion = q
    if prev_mode != "QUATERNION":
        e = pb.rotation_quaternion.to_euler(prev_mode)
        pb.rotation_mode = prev_mode
        pb.rotation_euler = e


def _build_heel_floor_lut(rig_obj: bpy.types.Object, body_obj: bpy.types.Object) -> list[float]:
    """Precompute exact world Z lift needed on `foot_ik` for each integer heel pitch 0..45 deg
    so ball/toe vertices remain above Z = +0.001 m without floor penetration under LBS."""
    lut: list[float] = [0.001]
    sol_mod = next((m for m in bpy.data.objects["Practice_Leotard"].modifiers if m.type == "SOLIDIFY"), None)
    was_vis = sol_mod.show_viewport if sol_mod else False
    if sol_mod:
        sol_mod.show_viewport = False

    for deg in range(1, 46):
        _reset_and_configure_rig(rig_obj)
        for s in ("L", "R"):
            rig_obj.pose.bones[f"foot_heel_ik.{s}"].rotation_mode = "XYZ"
            rig_obj.pose.bones[f"foot_heel_ik.{s}"].rotation_euler = (math.radians(float(deg)), 0.0, 0.0)
            rig_obj.pose.bones[f"toe_ik.{s}"].rotation_mode = "XYZ"
            rig_obj.pose.bones[f"toe_ik.{s}"].rotation_euler = (math.radians(-0.85 * float(deg)), 0.0, 0.0)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        me = body_obj.evaluated_get(deps).to_mesh()
        min_z = min(v.co.z for v in me.vertices)
        body_obj.evaluated_get(deps).to_mesh_clear()
        lut.append(max(0.001, -float(min_z) + 0.0015))

    if sol_mod:
        sol_mod.show_viewport = was_vis
    _reset_and_configure_rig(rig_obj)
    bpy.context.view_layer.update()
    return lut


def _interp_heel_lut(lut: list[float], deg: float) -> float:
    d = _clamp(deg, 0.0, float(len(lut) - 1))
    i0 = int(math.floor(d))
    i1 = min(len(lut) - 1, i0 + 1)
    frac = d - i0
    return lut[i0] * (1.0 - frac) + lut[i1] * frac


def verify_manifest_parity(rig_obj: bpy.types.Object) -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected = {entry["blender_deform_bone"] for entry in manifest["bones"]}
    actual = {b.name for b in rig_obj.data.bones if b.use_deform}
    if expected != actual:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise RuntimeError(f"Deform bone manifest mismatch! missing={missing}, extra={extra}")
    return len(actual)


def _keyframe_controlled_bones(rig_obj: bpy.types.Object, frame: int) -> None:
    bones = [
        "torso", "hips", "chest", "neck", "head", "eye.L", "eye.R",
    ]
    for s in ("L", "R"):
        bones.extend([
            f"shoulder.{s}", f"upper_arm_fk.{s}", f"forearm_fk.{s}", f"hand_fk.{s}",
            f"foot_ik.{s}", f"foot_heel_ik.{s}", f"toe_ik.{s}", f"thigh_ik_target.{s}",
        ])
        for fn in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
            for seg in ("01", "02", "03"):
                bones.append(f"{fn}.{seg}.{s}")

    for bname in bones:
        pb = rig_obj.pose.bones[bname]
        if bname in ("torso", f"foot_ik.L", f"foot_ik.R", f"thigh_ik_target.L", f"thigh_ik_target.R"):
            pb.keyframe_insert(data_path="location", frame=frame)
        if pb.rotation_mode == "QUATERNION":
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        else:
            pb.keyframe_insert(data_path="rotation_euler", frame=frame)


def retarget_clip(mocap_path: Path) -> dict[str, Any]:
    """Open fresh Phase 2 rig, retarget `mocap_path`, verify constraints & save blend."""
    bpy.ops.wm.open_mainfile(filepath=str(RIGGED_BLEND))
    rig_obj = bpy.data.objects["Experimental_Dancer_Rig"]
    body_obj = bpy.data.objects["HumanBody_Base"]

    # Ensure WebGL-exact LBS skinning (preserve volume disabled, matching Phase 2 contract)
    for mobj in bpy.data.objects:
        for mod in mobj.modifiers:
            if mod.type == "ARMATURE":
                mod.use_deform_preserve_volume = False

    def_count = verify_manifest_parity(rig_obj)
    heel_lut = _build_heel_floor_lut(rig_obj, body_obj)

    mocap = json.loads(mocap_path.read_text(encoding="utf-8"))
    clip_id = mocap["clip_id"]
    fps = float(mocap["fps"])
    frames = mocap["frames"]
    n_frames = len(frames)

    scene = bpy.context.scene
    scene.render.fps = max(1, int(round(fps)))
    scene.render.fps_base = scene.render.fps / fps
    scene.frame_start = 0
    scene.frame_end = n_frames - 1

    # Remove any pre-existing animation action so our clean bake owns 0..N-1
    if rig_obj.animation_data:
        rig_obj.animation_data_clear()

    # Exact Phase 2 rig anatomical rest geometry
    hip_rest_l = rig_obj.data.bones["DEF-thigh.L"].head_local.copy()
    hip_rest_r = rig_obj.data.bones["DEF-thigh.R"].head_local.copy()
    rest_hip_z = 0.5 * (hip_rest_l.z + hip_rest_r.z)  # 0.8391 m
    # Compute full upper+lower leg rest length directly from joint heads
    kn_rest_l = rig_obj.data.bones["DEF-shin.L"].head_local.copy()
    an_rest_l = rig_obj.data.bones["DEF-foot.L"].head_local.copy()
    full_thigh_len = (kn_rest_l - hip_rest_l).length
    full_shin_len = (an_rest_l - kn_rest_l).length
    max_safe_leg_reach = 0.985 * (full_thigh_len + full_shin_len)  # ~0.762 m

    rest_foot = {
        "L": rig_obj.data.bones["foot_ik.L"].head_local.copy(),
        "R": rig_obj.data.bones["foot_ik.R"].head_local.copy(),
    }
    rest_palm_basis = {}
    for s in ("L", "R"):
        wr = rig_obj.data.bones[f"hand_fk.{s}"].head_local
        idx = rig_obj.data.bones[f"f_index.01.{s}"].head_local
        mid = rig_obj.data.bones[f"f_middle.01.{s}"].head_local
        pnk = rig_obj.data.bones[f"f_pinky.01.{s}"].head_local
        rest_palm_basis[s] = _basis_from_fwd_lat((mid - wr), (idx - pnk))

    # Persistent temporal & stance state across frames
    prev_t: float | None = None
    f_root: Vector | None = None
    f_pelvis_yaw: float | None = None
    f_spine_dir: Vector | None = None
    f_sh_yaw: float | None = None
    f_head_fwd: Vector | None = None
    f_head_lat: Vector | None = None
    f_gaze_xy: Vector | None = None
    f_arm_u: dict[str, Vector | None] = {"L": None, "R": None}
    f_arm_f: dict[str, Vector | None] = {"L": None, "R": None}
    f_fa_twist: dict[str, float | None] = {"L": None, "R": None}
    f_hand_q: dict[str, Quaternion | None] = {"L": None, "R": None}
    f_bends: dict[str, dict[str, list[float]] | None] = {"L": None, "R": None}
    hand_missing_s: dict[str, float] = {"L": 0.0, "R": 0.0}

    f_foot_pos: dict[str, Vector | None] = {"L": None, "R": None}
    f_foot_yaw: dict[str, float | None] = {"L": None, "R": None}
    f_heel_deg: dict[str, float | None] = {"L": None, "R": None}
    f_knee_pole: dict[str, Vector | None] = {"L": None, "R": None}
    stance_locked: dict[str, bool] = {"L": False, "R": False}
    locked_xy: dict[str, Vector | None] = {"L": None, "R": None}
    locked_yaw: dict[str, float | None] = {"L": None, "R": None}

    reach_clamped_frames = 0
    invalid_frames = 0
    planted_counts = {"L": 0, "R": 0}

    for f_idx, fr in enumerate(frames):
        # Advance frame BEFORE editing controls so keyframes are never clobbered!
        scene.frame_set(f_idx)
        _reset_and_configure_rig(rig_obj)

        t_s = float(fr["t"])
        dt_s = max(1e-4, (t_s - prev_t) if prev_t is not None else (1.0 / fps))
        prev_t = t_s

        if not fr.get("valid") or not fr.get("body_points_local_m"):
            invalid_frames += 1
            # On brief invalid pose frame, hold previous smoothed pose safely
            bpy.context.view_layer.update()
            _keyframe_controlled_bones(rig_obj, f_idx)
            continue

        pts = [Vector(p) for p in fr["body_points_local_m"]]
        fc = fr["foot_contact"]
        raw_root = Vector(fr["root_translation_m"])
        jump_m = _clamp(float(fc.get("jump_height_m") or 0.0), 0.0, 0.25)

        # --------------------------------------------------------------
        # 1. Filtered Root Position & Initial Foot XY / Z Targets
        # --------------------------------------------------------------
        # Hip center in mocap local frame
        hip_c_src = 0.5 * (pts[MP_L_HP] + pts[MP_R_HP])
        sh_c_src = 0.5 * (pts[MP_L_SH] + pts[MP_R_SH])

        # Clamp pelvis Z cleanly within natural standing-to-deep-Araimandi envelope
        raw_hip_z = _clamp(raw_root.z + (0.4 * jump_m if jump_m > 0.015 else 0.0), 0.56, 0.822)
        cand_root_x = _clamp(raw_root.x, -1.2, 1.2)
        root_x_sm = _exp_smooth_scalar(f_root.x if f_root is not None else None, cand_root_x, dt_s, tau_s=0.085)

        pelvis_yaw_raw = _clamp(float(fr.get("pelvis_yaw_rad") or 0.0), math.radians(-35.0), math.radians(35.0))
        f_pelvis_yaw = _exp_smooth_scalar(f_pelvis_yaw, pelvis_yaw_raw, dt_s, tau_s=0.095)

        # Foot targets in world coords + hysteretic stance XY & yaw pinning
        side_cfgs = (
            ("L", 1.0, MP_L_HP, MP_L_KN, MP_L_AN, MP_L_HEEL, MP_L_FOOT, "left_planted", "left_height_m"),
            ("R", -1.0, MP_R_HP, MP_R_KN, MP_R_AN, MP_R_HEEL, MP_R_FOOT, "right_planted", "right_height_m"),
        )
        foot_world: dict[str, Vector] = {}
        foot_yaw_now: dict[str, float] = {}
        heel_deg_now: dict[str, float] = {}
        knee_src_world: dict[str, Vector] = {}
        raw_hip_cap_z = raw_hip_z

        for s, sx, i_hp, i_kn, i_an, i_hl, i_ft, k_pl, k_h in side_cfgs:
            rel_ank = pts[i_an] - hip_c_src
            # Preserve frontal step X while bounding radial horizontal stance cone so hips don't drop sharply at landing
            rel_x = rel_ank.x
            if abs(rel_x) < 0.06 and abs(root_x_sm) < 0.15:
                rel_x = sx * max(abs(rel_x), 0.09)
            rel_y = _clamp(rel_ank.y, -0.22, 0.20)
            rel_xy = Vector((_clamp(rel_x, -0.52, 0.52), rel_y))
            if rel_xy.length > 0.43:
                rel_xy = rel_xy.normalized() * 0.43
            world_xy = Vector((root_x_sm + rel_xy.x, rel_xy.y, 0.0))

            knee_rel = pts[i_kn] - hip_c_src
            knee_src_world[s] = Vector((
                root_x_sm + _clamp(knee_rel.x, -0.52, 0.52),
                _clamp(knee_rel.y, -0.35, 0.18),
                _clamp(raw_hip_z + knee_rel.z, 0.18, 0.72),
            ))

            # Vertical clearance: strictly calibrated `foot_contact` lift + jump (prevents raw Z noise from tilting heel)
            fh_m = _clamp(float(fc.get(k_h) or 0.0), 0.0, 0.45)
            planted = bool(fc.get(k_pl)) and jump_m < 0.015

            # Release guard: if hip translated so far that locked stance would exceed safe leg reach, unlock cleanly
            if planted and stance_locked[s] and locked_xy[s] is not None:
                hip_w = Vector((root_x_sm + hip_rest_l.x * sx, hip_rest_l.y, raw_hip_z))
                cand_ank = Vector((locked_xy[s].x, locked_xy[s].y, rest_foot[s].z))
                if (cand_ank - hip_w).length > max_safe_leg_reach + 0.05:
                    planted = False

            # Outward hip/foot turnout yaw (clamped to Phase-2-validated Bharatanatyam turnout +/-46 deg)
            f_dir = Vector((pts[i_ft].x - pts[i_hl].x, pts[i_ft].y - pts[i_hl].y, 0.0))
            squat_bias_deg = sx * (34.0 if raw_hip_z < 0.75 else 18.0)
            lo_y, hi_y = (5.0, 46.0) if sx > 0 else (-46.0, -5.0)
            if f_dir.length > 0.05:
                obs_deg = math.degrees(math.atan2(f_dir.x, -f_dir.y))
                raw_yaw = 0.45 * _clamp(obs_deg, lo_y, hi_y) + 0.55 * squat_bias_deg
            else:
                raw_yaw = squat_bias_deg
            raw_yaw = _clamp(raw_yaw, lo_y, hi_y)

            if planted:
                planted_counts[s] += 1
                if not stance_locked[s] or locked_xy[s] is None:
                    # Smoothly anchor touchdown XY at first frame of stance (or follow smoothed swing pos)
                    init_xy = Vector((f_foot_pos[s].x, f_foot_pos[s].y, 0.0)) if f_foot_pos[s] is not None else world_xy
                    locked_xy[s] = init_xy.lerp(world_xy, 0.35)
                    locked_yaw[s] = f_foot_yaw[s] if f_foot_yaw[s] is not None else raw_yaw
                stance_locked[s] = True
                tgt_xy = locked_xy[s]

                # Flat planted stance keeps heel_deg=0.0; only raise heel on genuine calibrated ball-stance elevation
                if fh_m >= 0.010:
                    raw_hdeg = _clamp((fh_m - 0.008) * 650.0, 0.0, 22.0)
                else:
                    raw_hdeg = 0.0
                f_heel_deg[s] = _exp_smooth_scalar(f_heel_deg[s], raw_hdeg, dt_s, tau_s=0.075)
                heel_deg_now[s] = f_heel_deg[s]
                ankle_z = rest_foot[s].z + _interp_heel_lut(heel_lut, heel_deg_now[s])
                target_foot = Vector((tgt_xy.x, tgt_xy.y, ankle_z))
                f_foot_pos[s] = target_foot.copy()
                f_foot_yaw[s] = locked_yaw[s]
            else:
                stance_locked[s] = False
                locked_xy[s] = None
                locked_yaw[s] = None
                lift_z = max(fh_m, jump_m)
                raw_hdeg = 16.0 if jump_m >= 0.015 else 0.0
                f_heel_deg[s] = _exp_smooth_scalar(f_heel_deg[s], raw_hdeg, dt_s, tau_s=0.065)
                heel_deg_now[s] = f_heel_deg[s]
                ankle_z = rest_foot[s].z + lift_z + _interp_heel_lut(heel_lut, heel_deg_now[s])
                raw_foot = Vector((world_xy.x, world_xy.y, _clamp(ankle_z, rest_foot[s].z + 0.0015, 0.56)))
                f_foot_pos[s] = _exp_smooth_vec(f_foot_pos[s], raw_foot, dt_s, tau_s=0.055)
                f_foot_yaw[s] = _exp_smooth_scalar(f_foot_yaw[s], raw_yaw, dt_s, tau_s=0.085)

            foot_world[s] = f_foot_pos[s].copy()
            foot_yaw_now[s] = f_foot_yaw[s]

            # Continuous support reach limit (faded smoothly by height off floor so touchdown never snaps hipZ!)
            support_w = _clamp(1.0 - (foot_world[s].z - rest_foot[s].z) / 0.14, 0.0, 1.0)
            if support_w > 0.05:
                dx = foot_world[s].x - (root_x_sm + hip_rest_l.x * sx)
                dy = foot_world[s].y - hip_rest_l.y
                hd2 = dx * dx + dy * dy
                if hd2 < max_safe_leg_reach * max_safe_leg_reach:
                    cap_z = foot_world[s].z + math.sqrt(max(1e-4, max_safe_leg_reach * max_safe_leg_reach - hd2))
                else:
                    cap_z = foot_world[s].z + 0.42
                blended_cap = raw_hip_z * (1.0 - support_w) + min(raw_hip_z, cap_z) * support_w
                raw_hip_cap_z = min(raw_hip_cap_z, blended_cap)

        # Inter-ankle safety spacing (prevent inner calf/ankle self-clipping when both in swing near floor)
        ank_l, ank_r = foot_world["L"], foot_world["R"]
        if abs(ank_l.z - ank_r.z) < 0.08:
            horiz = Vector((ank_l.x - ank_r.x, ank_l.y - ank_r.y, 0.0))
            if horiz.length < 0.14 and not (stance_locked["L"] and stance_locked["R"]):
                mid_xy = 0.5 * (Vector((ank_l.x, ank_l.y, 0.0)) + Vector((ank_r.x, ank_r.y, 0.0)))
                if not stance_locked["L"]:
                    ank_l.x = max(ank_l.x, mid_xy.x + 0.075)
                if not stance_locked["R"]:
                    ank_r.x = min(ank_r.x, mid_xy.x - 0.075)

        # Smooth pelvis Z AFTER continuous support reach guard, then soft-verify max IK reach
        if raw_hip_cap_z < raw_hip_z - 1e-3:
            reach_clamped_frames += 1
        target_root = Vector((root_x_sm, 0.0, raw_hip_cap_z))
        f_root = _exp_smooth_vec(f_root, target_root, dt_s, tau_s=0.075)
        for s, sx in (("L", 1.0), ("R", -1.0)):
            if stance_locked[s]:
                dx = foot_world[s].x - (f_root.x + hip_rest_l.x * sx)
                dy = foot_world[s].y - hip_rest_l.y
                hd2 = dx * dx + dy * dy
                if hd2 < max_safe_leg_reach * max_safe_leg_reach:
                    hard_cap = foot_world[s].z + math.sqrt(max(1e-4, max_safe_leg_reach * max_safe_leg_reach - hd2))
                    if f_root.z > hard_cap:
                        f_root.z = hard_cap

        # Move root `torso` (translation only; yaw sits cleanly on `hips` so `foot_ik` stays pure world!)
        dz_torso = f_root.z - rest_hip_z
        _move_bone_world(rig_obj, "torso", Vector((f_root.x, f_root.y, dz_torso)))

        # Apply IK leg controls (`foot_ik`, `foot_heel_ik`, `toe_ik`, `thigh_ik_target`)
        for s, sx in (("L", 1.0), ("R", -1.0)):
            ank_w = foot_world[s]
            _move_bone_world(rig_obj, f"foot_ik.{s}", ank_w - rest_foot[s])
            _rotate_bone_world(rig_obj, f"foot_ik.{s}", Matrix.Rotation(math.radians(foot_yaw_now[s]), 3, "Z"))

            hdeg = heel_deg_now[s]
            pb_heel = rig_obj.pose.bones[f"foot_heel_ik.{s}"]
            pb_toe = rig_obj.pose.bones[f"toe_ik.{s}"]
            pb_heel.rotation_mode = "XYZ"
            pb_heel.rotation_euler = (math.radians(hdeg), 0.0, 0.0)
            pb_toe.rotation_mode = "XYZ"
            pb_toe.rotation_euler = (math.radians(-0.85 * hdeg), 0.0, 0.0)

            # Smooth continuous knee pole target (no step threshold; blends Araimandi turnout & recorded knee)
            hip_w = Vector((f_root.x + hip_rest_l.x * sx, hip_rest_l.y, f_root.z))
            leg_axis = _safe_norm(ank_w - hip_w, Vector((0.0, 0.0, -1.0)))
            leg_mid = 0.5 * (hip_w + ank_w)
            kn_off = knee_src_world[s] - leg_mid
            kn_orth = kn_off - leg_axis * kn_off.dot(leg_axis)
            turnout_pole = Vector((math.sin(math.radians(foot_yaw_now[s])), -math.cos(math.radians(foot_yaw_now[s])), 0.0))
            turnout_orth = _safe_norm(turnout_pole - leg_axis * turnout_pole.dot(leg_axis), turnout_pole)
            w_obs = 0.70 * _clamp((kn_orth.length - 0.02) / 0.12, 0.0, 1.0)
            if kn_orth.length > 1e-4:
                pole_dir = _safe_norm(w_obs * kn_orth.normalized() + (1.0 - w_obs) * turnout_orth, turnout_orth)
            else:
                pole_dir = turnout_orth
            raw_pole_w = leg_mid + pole_dir * 0.65
            f_knee_pole[s] = _exp_smooth_vec(f_knee_pole[s], raw_pole_w, dt_s, tau_s=0.065)
            pole_rest = rig_obj.data.bones[f"thigh_ik_target.{s}"].head_local
            _move_bone_world(rig_obj, f"thigh_ik_target.{s}", f_knee_pole[s] - pole_rest)

        bpy.context.view_layer.update()

        # --------------------------------------------------------------
        # 3. Pelvis (`hips`), Upper Torso (`chest`), `neck`, `head` & Eyes
        # --------------------------------------------------------------
        _rotate_bone_world(rig_obj, "hips", Matrix.Rotation(f_pelvis_yaw * 0.65, 3, "Z"))

        spine_raw = _safe_norm(sh_c_src - hip_c_src, Vector((0.0, 0.0, 1.0)))
        f_spine_dir = _exp_smooth_vec(f_spine_dir, spine_raw, dt_s, tau_s=0.095).normalized()
        # Clamp forward/side torso tilt so spine remains dignified & upright
        pitch_sp = _clamp(math.atan2(-f_spine_dir.y, max(f_spine_dir.z, 0.1)), math.radians(-16.0), math.radians(18.0))
        roll_sp = _clamp(math.atan2(-f_spine_dir.x, max(f_spine_dir.z, 0.1)), math.radians(-18.0), math.radians(18.0))

        sh_line = pts[MP_L_SH] - pts[MP_R_SH]
        sh_yaw_raw = _clamp(math.atan2(sh_line.y, max(sh_line.x, 0.05)), math.radians(-35.0), math.radians(35.0))
        f_sh_yaw = _exp_smooth_scalar(f_sh_yaw, sh_yaw_raw, dt_s, tau_s=0.095)

        chest_rot = (
            Euler((pitch_sp * 0.65, -roll_sp * 0.65, f_sh_yaw * 0.65), "YXZ").to_matrix()
        )
        _rotate_bone_world(rig_obj, "chest", chest_rot)
        bpy.context.view_layer.update()

        # Head / Neck orientation from ears + nose
        ear_mid = 0.5 * (pts[MP_L_EAR] + pts[MP_R_EAR])
        raw_head_fwd = pts[MP_NOSE] - ear_mid
        # Clamp extreme monocular nose pitch to +/- 22 deg
        raw_head_fwd = Vector((
            raw_head_fwd.x,
            min(-0.04, raw_head_fwd.y),
            _clamp(raw_head_fwd.z, -0.045, 0.045),
        ))
        f_head_fwd = _exp_smooth_vec(f_head_fwd, _safe_norm(raw_head_fwd, Vector((0.0, -1.0, 0.0))), dt_s, tau_s=0.09)
        raw_head_lat = _safe_norm(pts[MP_L_EAR] - pts[MP_R_EAR], Vector((1.0, 0.0, 0.0)))
        f_head_lat = _exp_smooth_vec(f_head_lat, raw_head_lat, dt_s, tau_s=0.09)

        head_yaw = _clamp(math.atan2(f_head_fwd.x, -f_head_fwd.y), math.radians(-42.0), math.radians(42.0))
        head_pitch = _clamp(math.asin(_clamp(f_head_fwd.z, -0.5, 0.5)), math.radians(-20.0), math.radians(22.0))
        head_roll = _clamp(math.asin(_clamp(f_head_lat.z, -0.45, 0.45)), math.radians(-22.0), math.radians(22.0))

        # Split head rotation across `neck` (40%) and `head` (60%); note -X Euler pitches nose UP (+Z)
        _rotate_bone_world(rig_obj, "neck", Euler((-head_pitch * 0.4, -head_roll * 0.4, head_yaw * 0.4), "YXZ").to_matrix())
        bpy.context.view_layer.update()
        _rotate_bone_world(rig_obj, "head", Euler((-head_pitch, -head_roll, head_yaw), "YXZ").to_matrix())

        # Drishti eye glaze from face_expr `[5]=gaze_x, [6]=gaze_y` (or gentle focus tracking)
        fe = fr.get("face_expr")
        if fe and len(fe) >= 7:
            raw_gz = Vector((_clamp(float(fe[5]), -1.0, 1.0), _clamp(float(fe[6]), -1.0, 1.0), 0.0))
        else:
            raw_gz = Vector((0.0, 0.0, 0.0))
        f_gaze_xy = _exp_smooth_vec(f_gaze_xy, raw_gz, dt_s, tau_s=0.10)
        for s in ("L", "R"):
            pb_e = rig_obj.pose.bones[f"eye.{s}"]
            pb_e.rotation_mode = "XYZ"
            pb_e.rotation_euler = (math.radians(f_gaze_xy.y * 7.0), 0.0, math.radians(-f_gaze_xy.x * 11.0))

        bpy.context.view_layer.update()

        # --------------------------------------------------------------
        # 4. Scapula, Upper Arm, Forearm Twist, Wrist & Mudra Fingers
        # --------------------------------------------------------------
        arm_cfgs = (
            ("L", 1.0, MP_L_SH, MP_L_EL, MP_L_WR, "left_hand"),
            ("R", -1.0, MP_R_SH, MP_R_EL, MP_R_WR, "right_hand"),
        )
        for s, sx, i_sh, i_el, i_wr, k_hand in arm_cfgs:
            v_upper = _safe_norm(pts[i_el] - pts[i_sh], Vector((sx * 0.7, -0.1, -0.7)))
            v_fore = _safe_norm(pts[i_wr] - pts[i_el], Vector((sx * 0.5, -0.6, -0.6)))
            f_arm_u[s] = _exp_smooth_vec(f_arm_u[s], v_upper, dt_s, tau_s=0.065).normalized()
            f_arm_f[s] = _exp_smooth_vec(f_arm_f[s], v_fore, dt_s, tau_s=0.065).normalized()

            # Gentle scapular elevation/protraction distributes deltoid/axilla stretch naturally
            elev_deg = _clamp((f_arm_u[s].z + 0.50) * 22.0, -8.0, 22.0)
            pro_deg = _clamp(-f_arm_u[s].y * 12.0, -10.0, 12.0)
            pb_sh = rig_obj.pose.bones[f"shoulder.{s}"]
            pb_sh.rotation_mode = "YXZ"
            pb_sh.rotation_euler = (math.radians(elev_deg), 0.0, math.radians(sx * pro_deg))
            bpy.context.view_layer.update()

            # Compute anatomical elbow hinge plane normal so upper_arm twists naturally with forearm
            bend_norm = f_arm_u[s].cross(f_arm_f[s])
            align_x = bend_norm.normalized() if f_arm_u[s].angle(f_arm_f[s], 0.0) > math.radians(14.0) and bend_norm.length > 1e-4 else None
            _aim_fk_bone_world(rig_obj, f"upper_arm_fk.{s}", f_arm_u[s], twist_deg=0.0, align_x_hint=align_x)
            bpy.context.view_layer.update()

            # Read hand data + palm orientation
            hdata = fr.get(k_hand)
            if hdata is not None:
                hand_missing_s[s] = 0.0
                pfwd = Vector(hdata["palm_fwd_vec"])
                plat = Vector(hdata["palm_lat_vec"])
                tgt_basis = _basis_from_fwd_lat(pfwd, plat)
                raw_hand_w = (tgt_basis @ rest_palm_basis[s].inverted()).to_quaternion()
                f_hand_q[s] = _exp_smooth_quat(f_hand_q[s], raw_hand_w, dt_s, tau_s=0.075)

                # Smooth each finger phalanx flexion triplet (MCP, PIP, DIP) with self-overlap safe limits
                prev_b = f_bends[s]
                curr_b = hdata["bends_rad"]
                sm_b: dict[str, list[float]] = {}
                caps_rad = (
                    (math.radians(34.0), math.radians(38.0), math.radians(30.0)),
                    (math.radians(58.0), math.radians(66.0), math.radians(42.0)),
                )
                for fname, vals in curr_b.items():
                    lim = caps_rad[0] if fname == "thumb" else caps_rad[1]
                    if prev_b and fname in prev_b:
                        a_h = _alpha(dt_s, 0.075)
                        sm_b[fname] = [
                            _clamp(prev_b[fname][j] + (_clamp(float(vals[j]), -0.07, lim[j]) - prev_b[fname][j]) * a_h, -0.07, lim[j])
                            for j in range(3)
                        ]
                    else:
                        sm_b[fname] = [_clamp(float(v), -0.07, lim[j]) for j, v in enumerate(vals)]
                f_bends[s] = sm_b
            else:
                hand_missing_s[s] += dt_s
                # Graceful relaxation if hand lost for > 0.25 s
                if hand_missing_s[s] > 0.25:
                    # Mild default Pataka extension matching forearm direction
                    fallback_b = _basis_from_fwd_lat(f_arm_f[s], Vector((0.0, 0.0, 1.0)))
                    fb_q = (fallback_b @ rest_palm_basis[s].inverted()).to_quaternion()
                    f_hand_q[s] = _exp_smooth_quat(f_hand_q[s], fb_q, dt_s, tau_s=0.25)
                    if f_bends[s] is not None:
                        a_rel = _alpha(dt_s, 0.25)
                        for fname in f_bends[s]:
                            neutral = [0.25, 0.15, 0.05] if fname == "thumb" else [0.05, 0.05, 0.03]
                            f_bends[s][fname] = [f_bends[s][fname][j] + (neutral[j] - f_bends[s][fname][j]) * a_rel for j in range(3)]

            # Forearm pronation/supination share from target hand lateral axis relative to current forearm
            _aim_fk_bone_world(rig_obj, f"forearm_fk.{s}", f_arm_f[s], twist_deg=0.0)
            bpy.context.view_layer.update()

            twist_target_deg = 0.0
            if f_hand_q[s] is not None:
                # Target hand X (thumb/index-pinky span) projected onto plane orthogonal to forearm
                fa_mat = rig_obj.pose.bones[f"forearm_fk.{s}"].matrix.to_3x3()
                cur_fa_x = fa_mat.col[0].normalized()
                cur_fa_y = fa_mat.col[1].normalized()
                tgt_hand_x = (f_hand_q[s].to_matrix() @ rest_palm_basis[s]).col[0]
                proj_hx = tgt_hand_x - cur_fa_y * tgt_hand_x.dot(cur_fa_y)
                if proj_hx.length > 0.15:
                    proj_hx.normalize()
                    ang = math.degrees(cur_fa_x.angle(proj_hx, 0.0))
                    sgn = 1.0 if cur_fa_x.cross(proj_hx).dot(cur_fa_y) >= 0.0 else -1.0
                    # Compare signed twist vs forearm rest expectation (~70% absorbed into forearm pronation/supination)
                    twist_target_deg = _clamp(sgn * ang * 0.65, -85.0, 85.0)
            f_fa_twist[s] = _exp_smooth_scalar(f_fa_twist[s], twist_target_deg, dt_s, tau_s=0.085)
            _aim_fk_bone_world(rig_obj, f"forearm_fk.{s}", f_arm_f[s], twist_deg=f_fa_twist[s])
            bpy.context.view_layer.update()

            # Orient hand_fk cleanly and clamp relative wrist bend/twist so wrist stays poised without limp droop
            if f_hand_q[s] is not None:
                _rotate_bone_world(rig_obj, f"hand_fk.{s}", f_hand_q[s].to_matrix())
                _clamp_angle_wrt_parent(rig_obj, f"hand_fk.{s}", max_deg=44.0)

            # Apply smoothed finger curls with subtle anatomical lateral splay so fingers avoid slicing
            splay_deg = {"f_index": 3.5, "f_middle": 0.5, "f_ring": -2.0, "f_pinky": -5.5}
            if f_bends[s] is not None:
                for fname in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
                    rads = f_bends[s].get(fname, [0.05, 0.05, 0.03])
                    avg_curl = sum(rads) / 3.0
                    for j, seg in enumerate(("01", "02", "03")):
                        pb_f = rig_obj.pose.bones[f"{fname}.{seg}.{s}"]
                        pb_f.rotation_mode = "XYZ"
                        if fname == "thumb" and j == 0:
                            z_add = math.radians((-8.0 if avg_curl < 0.25 else 5.0) * sx)
                        elif j == 0 and fname in splay_deg:
                            z_add = math.radians(splay_deg[fname] * sx)
                        else:
                            z_add = 0.0
                        pb_f.rotation_euler = (rads[j], 0.0, z_add)

        bpy.context.view_layer.update()
        _keyframe_controlled_bones(rig_obj, f_idx)

    # Save isolated retargeted .blend on D:
    out_blend = EXP_DIR / f"phase4_retarget_{clip_id}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))

    return {
        "clip_id": clip_id,
        "output_blend": str(out_blend.relative_to(ROOT)),
        "deform_bone_count": def_count,
        "n_frames": n_frames,
        "fps": fps,
        "invalid_frames": invalid_frames,
        "reach_clamped_frames": reach_clamped_frames,
        "planted_frames": planted_counts,
    }


def main() -> None:
    _ensure_d_temp()
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", type=str, default=None, help="Single clip_id to retarget (default: all mocap clips)")
    args = parser.parse_args(argv)

    if args.clip:
        targets = [MOCAP_DIR / f"{args.clip}.json"]
    else:
        targets = sorted(MOCAP_DIR.glob("*.json"))

    if not targets or any(not p.is_file() for p in targets):
        raise FileNotFoundError(f"Missing mocap files in {MOCAP_DIR}: {targets}")

    summaries = []
    for mpath in targets:
        print(f"=== Retargeting {mpath.name} ===")
        res = retarget_clip(mpath)
        summaries.append(res)
        print("RETARGET_DONE:", json.dumps(res))

    print("PHASE4_RETARGET_ALL_COMPLETE:", json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
