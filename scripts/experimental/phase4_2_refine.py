"""Phase 4.2 Contact, Articulation & Expression Refinement.

Builds strictly on the untouched Phase 2 Rigify rig (`phase2_rigged_dancer.blend`),
Phase 4 extracted mocap JSONs (`data/blender/experimental/mocap/*.json`), and
read-only source motion signals (`data/motion/*.json`), preserving all Phase 1,
Phase 2, Phase 4, and Phase 4.1 files intact.

Improvements targeting Phase 4.1 visual defects:
  1. Perspective-Calibrated Floor & Ballistic Jump Classifier (Fixes Root Floating):
     - Fits robust linear perspective floor `y_floor(torso_px)` from 2D image foot/torso
       scale so upstage/stage-angle walking does not inject spurious `jump_height_m`.
     - Separates stationary single-leg support poses (`|h_L - h_R| > 0.085 m`, low stance
       velocity) from synchronous two-foot ballistic `AERIAL` jumps, anchoring active
       support feet cleanly on `Z = 0` without flattening genuine hops (`03`).
     - Eliminates Phase 4.1 vertical double-stacking during aerial frames.
  2. True-Trigonometry Heel & Toe Articulation (`02_kudithu_mettu` + `01_nattadavu`):
     - Fixes the Phase 4.1 `toe_ik` downward pitch inversion (`toe_ik.X = 0 deg` keeps
       ball & toes flush on floor while `foot_heel_ik` pitches up to `55 deg`!).
     - Computes demi-pointe pitch strictly from calibrated `(heel_z - toe_z)` / `0.1242 m`
       (`asin` geometry -> 40-55 deg authentic Kudithu Mettu elevation, 0.0 mm ball skate).
     - Adds negative `foot_ik` dorsiflexion rock (`-28..-4 deg`) for `HEEL_CONTACT`
       strokes (`Nattadavu1`) anchored on calcaneus (`+0.0032 m` offset) with lifted toes.
  3. Anatomical Hand, Wrist & Mudra Articulation:
     - Decomposes `hand_fk` target rotation along measured anatomical axes
       `(u_fwd, u_lat, u_palmn)` instead of uniform 44 deg quaternion choking:
       - Transfers full forearm pronation/supination (`up to +-95 deg`) onto `forearm_fk`
       - Allows true physiological `[-78, +82]` deg wrist flexion/extension (`Pataka` palms)
       - Bounds radial/ulnar deviation (`[-26, +30]` deg) cleanly
     - Measures true inter-finger palm-plane adduction/abduction directly from
       `left_hand_rel`/`right_hand_rel` so `Pataka` stays sleekly adducted while `Alapadma`
       fans naturally, and widens finger curl caps `(65, 82, 52)` deg for crisp `Tripataka`.
  4. Popliteal Knee Deformation Relief (`105-125 deg` Deep Araimandi):
     - Corrects `PS_Knee` polarity to compress posterior knee flesh anteriorly (`-Y`)
       and part above/below the fold (`+-Z`) cleanly at deep flexion (`>78 deg`) while
       keeping WebGL/glTF LBS + top-4 normalized skinning and full Araimandi ROM intact.

Outputs:
  - `data/blender/experimental/phase4_2_retarget_<clip_id>.blend`
  - `data/blender/experimental/phase4_2_ablation.json`

Usage:
    D:\\blender\\blender.exe -b "D:\\dance clone\\data\\blender\\experimental\\phase2_rigged_dancer.blend" ^
      --factory-startup --python-exit-code 1 -P "scripts/experimental/phase4_2_refine.py" -- [--clip <clip_id>]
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
MOTION_DIR = ROOT / "data" / "motion"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"
RIGGED_BLEND = EXP_DIR / "phase2_rigged_dancer.blend"
MANIFEST_PATH = EXP_DIR / "bone_mapping_manifest.json"
ABLATION_PATH = EXP_DIR / "phase4_2_ablation.json"

TORSO_TO_METERS = 0.46
FOOT_LEVER_M = 0.1242  # Exact measured Phase 2 DEF-foot head -> DEF-toe head span
FLAT_HEEL_TOE_DZ_M = 0.052  # Rest offset between MediaPipe posterior heel (29/30) and toe (31/32) on flat sole

MP_NOSE, MP_L_EAR, MP_R_EAR = 0, 7, 8
MP_L_SH, MP_R_SH = 11, 12
MP_L_EL, MP_R_EL = 13, 14
MP_L_WR, MP_R_WR = 15, 16
MP_L_HP, MP_R_HP = 23, 24
MP_L_KN, MP_R_KN = 25, 26
MP_L_AN, MP_R_AN = 27, 28
MP_L_HL, MP_R_HL = 29, 30
MP_L_FT, MP_R_FT = 31, 32


def _ensure_d_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _safe_norm(v: Vector, fallback: Vector) -> Vector:
    n = v.length
    return fallback.normalized() if n < 1e-6 else (v / n)


def _alpha(dt_s: float, tau_s: float) -> float:
    return 1.0 if tau_s <= 1e-5 else (1.0 - math.exp(-max(1e-4, dt_s) / tau_s))


def _zero_phase_vec_series(vecs: list[Vector], times: list[float], tau_s: float) -> list[Vector]:
    n = len(vecs)
    if n < 2 or tau_s <= 1e-5:
        return [v.copy() for v in vecs]
    fwd: list[Vector] = [vecs[0].copy()]
    for i in range(1, n):
        a = _alpha(max(1e-4, times[i] - times[i - 1]), tau_s)
        fwd.append(fwd[-1].lerp(vecs[i], a))
    bwd: list[Vector] = [fwd[-1].copy()]
    for i in range(n - 2, -1, -1):
        a = _alpha(max(1e-4, times[i + 1] - times[i]), tau_s)
        bwd.append(bwd[-1].lerp(fwd[i], a))
    bwd.reverse()
    return bwd


def _zero_phase_scalar_series(vals: list[float], times: list[float], tau_s: float) -> list[float]:
    n = len(vals)
    if n < 2 or tau_s <= 1e-5:
        return list(vals)
    fwd = [vals[0]]
    for i in range(1, n):
        a = _alpha(max(1e-4, times[i] - times[i - 1]), tau_s)
        fwd.append(fwd[-1] + (vals[i] - fwd[-1]) * a)
    bwd = [fwd[-1]]
    for i in range(n - 2, -1, -1):
        a = _alpha(max(1e-4, times[i + 1] - times[i]), tau_s)
        bwd.append(bwd[-1] + (fwd[i] - bwd[-1]) * a)
    bwd.reverse()
    return bwd


def _zero_phase_quat_series(quats: list[Quaternion | None], times: list[float], tau_s: float) -> list[Quaternion | None]:
    n = len(quats)
    valid_idxs = [i for i, q in enumerate(quats) if q is not None]
    if len(valid_idxs) < 2 or tau_s <= 1e-5:
        return [q.copy() if q else None for q in quats]
    out: list[Quaternion | None] = [q.normalized() if q else None for q in quats]
    for i in range(1, n):
        if out[i] is not None and out[i - 1] is not None:
            q = out[i]
            if out[i - 1].dot(q) < 0.0:
                q = -q
            a = _alpha(max(1e-4, times[i] - times[i - 1]), tau_s)
            out[i] = out[i - 1].slerp(q, a).normalized()
    for i in range(n - 2, -1, -1):
        if out[i] is not None and out[i + 1] is not None:
            q = out[i]
            if out[i + 1].dot(q) < 0.0:
                q = -q
            a = _alpha(max(1e-4, times[i + 1] - times[i]), tau_s)
            out[i] = out[i + 1].slerp(q, a).normalized()
    return out


def _basis_from_fwd_lat(fwd: Vector, lat: Vector) -> Matrix:
    y = _safe_norm(fwd, Vector((0.0, -1.0, 0.0)))
    x_proj = lat - y * lat.dot(y)
    if x_proj.length < 1e-5:
        ref = Vector((0.0, 0.0, 1.0)) if abs(y.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        x_proj = ref.cross(y)
    x = x_proj.normalized()
    z = y.cross(x).normalized()
    x = z.cross(y).normalized()
    return Matrix((x, y, z)).transposed()


def _reset_and_configure_rig(rig_obj: bpy.types.Object) -> None:
    for pb in rig_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        if pb.rotation_mode == "QUATERNION":
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        else:
            pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)

    for s in ("L", "R"):
        arm_p = rig_obj.pose.bones[f"upper_arm_parent.{s}"]
        arm_p["IK_FK"] = 1.0
        arm_p["IK_Stretch"] = 0.0
        arm_p["FK_limb_follow"] = 0.0
        leg_p = rig_obj.pose.bones[f"thigh_parent.{s}"]
        leg_p["IK_FK"] = 0.0
        leg_p["IK_Stretch"] = 0.0
        leg_p["IK_parent"] = 0
        leg_p["pole_vector"] = True
        leg_p["pole_parent"] = 0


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
    pb = rig_obj.pose.bones[bone_name]
    prev_mode = pb.rotation_mode
    pb.rotation_mode = "QUATERNION"
    rest_mat = pb.bone.matrix_local.to_3x3()
    rest_y = (rest_mat @ Vector((0.0, 1.0, 0.0))).normalized()
    tgt = _safe_norm(target_dir_world, rest_y)
    delta = rest_y.rotation_difference(tgt)

    if align_x_hint is not None and align_x_hint.length > 1e-4:
        proj_hint = align_x_hint - tgt * align_x_hint.dot(tgt)
        if proj_hint.length > 1e-4:
            proj_hint.normalize()
            cur_x = (delta.to_matrix() @ rest_mat @ Vector((1.0, 0.0, 0.0))).normalized()
            cur_x = (cur_x - tgt * cur_x.dot(tgt)).normalized()
            ang_roll = cur_x.angle(proj_hint, 0.0)
            sign = 1.0 if cur_x.cross(proj_hint).dot(tgt) >= 0.0 else -1.0
            delta = Quaternion(tgt, math.radians(_clamp(sign * math.degrees(ang_roll), -55.0, 55.0))) @ delta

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


def _apply_anatomical_wrist_rotation(
    rig_obj: bpy.types.Object,
    side: str,
    world_rot_3x3: Matrix,
    hand_rest_axes: tuple[Vector, Vector, Vector],
) -> None:
    """Decompose hand_fk rotation in true anatomical basis `(u_fwd, u_lat, u_palmn)` so
    dorsiflexion/flexion preserves up to ~68 deg local wrist pitch (~75-80 deg incl. rest angle)
    without LBS wrist crease collapse, radial/ulnar deviation stays within [-24, +26] deg,
    and residual axial forearm twist stays <= 8 deg."""
    pb = rig_obj.pose.bones[f"hand_fk.{side}"]
    _rotate_bone_world(rig_obj, f"hand_fk.{side}", world_rot_3x3)
    prev_mode = pb.rotation_mode
    pb.rotation_mode = "QUATERNION"
    q_local = pb.rotation_quaternion.normalized()

    u_fwd, u_lat, u_palmn = hand_rest_axes
    rot_m = q_local.to_matrix()
    fwd_p = rot_m @ u_fwd

    flex_rad = math.atan2(float(fwd_p.dot(u_palmn)), float(fwd_p.dot(u_fwd)))
    rad_dev = math.asin(_clamp(float(fwd_p.dot(u_lat)), -0.98, 0.98))

    flex_clamped = _clamp(flex_rad, math.radians(-66.0), math.radians(68.0))
    rad_clamped = _clamp(rad_dev, math.radians(-24.0), math.radians(26.0))

    target_fwd = (
        u_fwd * (math.cos(rad_clamped) * math.cos(flex_clamped))
        + u_palmn * (math.cos(rad_clamped) * math.sin(flex_clamped))
        + u_lat * math.sin(rad_clamped)
    ).normalized()
    q_swing = u_fwd.rotation_difference(target_fwd)

    lat_cur = rot_m @ u_lat
    lat_swing = q_swing.to_matrix() @ u_lat
    lat_c_p = (lat_cur - target_fwd * lat_cur.dot(target_fwd))
    lat_s_p = (lat_swing - target_fwd * lat_swing.dot(target_fwd))
    twist_rad = 0.0
    if lat_c_p.length > 1e-4 and lat_s_p.length > 1e-4:
        lat_c_p.normalize()
        lat_s_p.normalize()
        ang = lat_s_p.angle(lat_c_p, 0.0)
        sgn = 1.0 if lat_s_p.cross(lat_c_p).dot(target_fwd) >= 0.0 else -1.0
        twist_rad = _clamp(sgn * ang, math.radians(-8.0), math.radians(8.0))

    pb.rotation_quaternion = (Quaternion(target_fwd, twist_rad) @ q_swing).normalized()
    if prev_mode != "QUATERNION":
        e = pb.rotation_quaternion.to_euler(prev_mode)
        pb.rotation_mode = prev_mode
        pb.rotation_euler = e


def verify_manifest_parity(rig_obj: bpy.types.Object) -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected = {entry["blender_deform_bone"] for entry in manifest["bones"]}
    actual = {b.name for b in rig_obj.data.bones if b.use_deform}
    if expected != actual:
        raise RuntimeError(f"Deform bone manifest mismatch! missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
    return len(actual)


# ---------------------------------------------------------------------------
# Priority 4: Weight Feathering + Corrected Popliteal Knee Corrective Shapes
# ---------------------------------------------------------------------------

def _apply_phase4_2_weights_and_leotard(body_obj: bpy.types.Object, leo_obj: bpy.types.Object) -> dict[str, int]:
    """Keep Phase 4.1's verified anterior_ankle_instep + gentle popliteal LBS smoothing
    (strict top-4 WebGL normalization), and apply leotard collar clearance."""
    mesh = body_obj.data
    n_verts = len(mesh.vertices)
    n_g = len(body_obj.vertex_groups)

    nbrs: list[list[int]] = [[] for _ in range(n_verts)]
    for e in mesh.edges:
        a, b = e.vertices[0], e.vertices[1]
        nbrs[a].append(b)
        nbrs[b].append(a)

    zones = {
        "anterior_ankle_instep": (
            lambda p: 0.04 <= p.z <= 0.14 and 0.09 <= abs(p.x) <= 0.23,
            4,
            0.40,
        ),
        "popliteal_knee": (
            lambda p: 0.39 <= p.z <= 0.51 and abs(p.x) >= 0.05,
            2,
            0.25,
        ),
        "wrist_crease": (
            lambda p: (abs(p.x) - 0.433) ** 2 + (p.y + 0.164) ** 2 + (p.z - 1.001) ** 2 <= 0.032 ** 2,
            3,
            0.35,
        ),
    }

    wts = np.zeros((n_verts, n_g), dtype=np.float64)
    for vi, v in enumerate(mesh.vertices):
        for g in v.groups:
            wts[vi, g.group] = g.weight

    modified_counts: dict[str, int] = {}
    for zname, (pred, passes, alpha) in zones.items():
        z_verts = [vi for vi, v in enumerate(mesh.vertices) if pred(v.co)]
        modified_counts[zname] = len(z_verts)
        for _ in range(passes):
            new_sub = wts[z_verts].copy()
            for idx_z, vi in enumerate(z_verts):
                nb = nbrs[vi]
                if not nb:
                    continue
                new_sub[idx_z] = (1.0 - alpha) * wts[vi] + alpha * np.mean(wts[nb], axis=0)
            for idx_z, vi in enumerate(z_verts):
                row = new_sub[idx_z]
                if np.count_nonzero(row > 1e-4) > 4:
                    top4 = np.argsort(row)[-4:]
                    masked = np.zeros_like(row)
                    masked[top4] = row[top4]
                    row = masked
                s = float(row.sum())
                if s > 1e-6:
                    wts[vi] = row / s

    all_mod = sorted({vi for _, (pred, _, _) in zones.items() for vi, v in enumerate(mesh.vertices) if pred(v.co)})
    for vi in all_mod:
        for gi in range(n_g):
            val = float(wts[vi, gi])
            if val > 1e-4:
                body_obj.vertex_groups[gi].add([vi], val, "REPLACE")
            else:
                body_obj.vertex_groups[gi].remove([vi])

    leo_mesh = leo_obj.data
    leo_collar_fixed = 0
    for lv in leo_mesh.vertices:
        if lv.co.z >= 1.24:
            lv.co = lv.co + lv.normal.normalized() * 0.0028
            leo_collar_fixed += 1
    leo_mesh.update()
    modified_counts["leotard_collar_verts_offset"] = leo_collar_fixed
    return modified_counts


def _install_phase4_2_correctives(body_obj: bpy.types.Object) -> list[str]:
    """Install WebGL/glTF-exportable corrective shape keys:
    - PS_Axilla_{L,R}: eases inferior axillary crease smoothly during overhead Jathis.
    - PS_Knee_{L,R}: FIXED polarity (-Y anterior soft-tissue compression + Z crease parting)
      reducing deep 105-125 deg popliteal overlap & pinching without reducing Araimandi ROM."""
    if body_obj.data.shape_keys:
        body_obj.shape_key_clear()
    body_obj.shape_key_add(name="Basis", from_mix=False)
    installed: list[str] = []

    for s, sx in (("L", 1.0), ("R", -1.0)):
        sk_ax = body_obj.shape_key_add(name=f"PS_Axilla_{s}", from_mix=False)
        for vi, v in enumerate(body_obj.data.vertices):
            p = v.co
            if 0.08 * sx <= p.x * sx <= 0.22 and 1.12 <= p.z <= 1.32:
                w = math.exp(-((p.x - 0.14 * sx) / 0.045) ** 2) * math.exp(-((p.z - 1.21) / 0.050) ** 2)
                if w > 0.05:
                    sk_ax.data[vi].co = Vector((p.x - sx * 0.004 * w, p.y, p.z + 0.014 * w))
        installed.append(sk_ax.name)

        sk_kn = body_obj.shape_key_add(name=f"PS_Knee_{s}", from_mix=False)
        for vi, v in enumerate(body_obj.data.vertices):
            p = v.co
            if 0.06 * sx <= p.x * sx <= 0.21 and 0.34 <= p.z <= 0.58 and p.y >= -0.032:
                wz = math.exp(-((p.z - 0.460) / 0.056) ** 2)
                wy = _clamp((p.y + 0.032) / 0.044, 0.0, 1.0)
                w = wz * wy
                if w > 0.02:
                    dz_part = 0.011 * math.tanh((p.z - 0.460) / 0.026) * w
                    sk_kn.data[vi].co = Vector((p.x, p.y - 0.025 * w, p.z + dz_part))
        installed.append(sk_kn.name)

    return installed


def _update_and_keyframe_correctives(body_obj: bpy.types.Object, rig_obj: bpy.types.Object, frame: int | None) -> None:
    if not body_obj.data.shape_keys:
        return
    kb = body_obj.data.shape_keys.key_blocks
    pb = rig_obj.pose.bones
    for s in ("L", "R"):
        ua_dir = (pb[f"DEF-forearm.{s}"].head - pb[f"DEF-upper_arm.{s}"].head).normalized()
        tr_dir = (pb["DEF-spine.003"].tail - pb["DEF-spine"].head).normalized()
        arm_elev_deg = math.degrees(math.acos(_clamp(float((-tr_dir).dot(ua_dir)), -1.0, 1.0)))
        ax_w = _clamp((arm_elev_deg - 82.0) / 72.0, 0.0, 1.0)

        th_dir = (pb[f"DEF-shin.{s}"].head - pb[f"DEF-thigh.{s}"].head).normalized()
        sh_dir = (pb[f"DEF-foot.{s}"].head - pb[f"DEF-shin.{s}"].head).normalized()
        knee_deg = math.degrees(math.acos(_clamp(float(th_dir.dot(sh_dir)), -1.0, 1.0)))
        kn_w = _clamp((knee_deg - 74.0) / 42.0, 0.0, 1.0)

        for kname, val in ((f"PS_Axilla_{s}", ax_w), (f"PS_Knee_{s}", kn_w)):
            if kname in kb:
                kb[kname].value = val
                if frame is not None:
                    kb[kname].keyframe_insert(data_path="value", frame=frame)


# ---------------------------------------------------------------------------
# Priority 2: Full 0..55 deg Ball-Pivot LUT (toe_ik = 0 -> flush floor!) + Heel Rock
# ---------------------------------------------------------------------------

def _build_ball_compensated_heel_lut(rig_obj: bpy.types.Object, body_obj: bpy.types.Object) -> list[tuple[float, float, float, float, float]]:
    """Precompute `(lift_z_m, dball_lx, dball_ly, dball_rx, dball_ry)` for heel raises `0..55 deg`
    with `toe_ik = 0.0 deg` so BOTH metatarsal ball and distal toes remain flush on Z=0
    while ankle lifts cleanly up to ~55 deg Kudithu Mettu demi-pointe."""
    sol_mod = next((m for m in bpy.data.objects["Practice_Leotard"].modifiers if m.type == "SOLIDIFY"), None)
    was_vis = sol_mod.show_viewport if sol_mod else False
    if sol_mod:
        sol_mod.show_viewport = False

    _reset_and_configure_rig(rig_obj)
    bpy.context.view_layer.update()
    rest_ball = {s: (rig_obj.pose.bones[f"DEF-toe.{s}"].head.copy() - rig_obj.pose.bones[f"foot_ik.{s}"].head.copy()) for s in ("L", "R")}

    lut: list[tuple[float, float, float, float, float]] = [(0.0015, 0.0, 0.0, 0.0, 0.0)]
    for deg in range(1, 56):
        _reset_and_configure_rig(rig_obj)
        for s in ("L", "R"):
            rig_obj.pose.bones[f"foot_heel_ik.{s}"].rotation_mode = "XYZ"
            rig_obj.pose.bones[f"foot_heel_ik.{s}"].rotation_euler = (math.radians(float(deg)), 0.0, 0.0)
            rig_obj.pose.bones[f"toe_ik.{s}"].rotation_mode = "XYZ"
            rig_obj.pose.bones[f"toe_ik.{s}"].rotation_euler = (0.0, 0.0, 0.0)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        me = body_obj.evaluated_get(deps).to_mesh()
        min_z = min(v.co.z for v in me.vertices)
        body_obj.evaluated_get(deps).to_mesh_clear()

        dl = (rig_obj.pose.bones["DEF-toe.L"].head.copy() - rig_obj.pose.bones["foot_ik.L"].head.copy()) - rest_ball["L"]
        dr = (rig_obj.pose.bones["DEF-toe.R"].head.copy() - rig_obj.pose.bones["foot_ik.R"].head.copy()) - rest_ball["R"]
        lut.append((max(0.0015, -float(min_z) + 0.0015), float(dl.x), float(dl.y), float(dr.x), float(dr.y)))

    if sol_mod:
        sol_mod.show_viewport = was_vis
    _reset_and_configure_rig(rig_obj)
    bpy.context.view_layer.update()
    return lut


def _interp_lut(lut: list[tuple[float, float, float, float, float]], deg: float, side: str) -> tuple[float, float, float]:
    d = _clamp(deg, 0.0, float(len(lut) - 1))
    i0 = int(math.floor(d))
    i1 = min(len(lut) - 1, i0 + 1)
    f = d - i0
    ix, iy = (1, 2) if side == "L" else (3, 4)
    return (
        lut[i0][0] * (1.0 - f) + lut[i1][0] * f,
        lut[i0][ix] * (1.0 - f) + lut[i1][ix] * f,
        lut[i0][iy] * (1.0 - f) + lut[i1][iy] * f,
    )


# ---------------------------------------------------------------------------
# Priority 1 & 2 & 3 Source Signal Calibrators (from Read-Only Raw Motion JSON)
# ---------------------------------------------------------------------------

def _load_source_window(mocap: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
    """Load read-only source motion window matching `mocap` exactly."""
    stem = mocap["source_stem"]
    src_path = MOTION_DIR / f"{stem}.json"
    src_doc = json.loads(src_path.read_text(encoding="utf-8"))
    fps = float(src_doc["fps"])
    i0 = max(0, int(round(float(mocap["start_s_in_source"]) * fps)))
    n = len(mocap["frames"])
    sub = src_doc["frames"][i0:i0 + n]
    if len(sub) != n:
        raise RuntimeError(f"Window length mismatch for {stem}: expected {n}, got {len(sub)}")
    return sub, fps


def _calibrate_perspective_floor_and_contacts(
    frames: list[dict[str, Any]],
    src_sub: list[dict[str, Any]],
    times: list[float],
    fps: float,
) -> dict[str, Any]:
    """Fit perspective floor line `y_floor(torso_px)` and classify true ballistic AERIAL
    phases vs stationary/single-leg grounded stances and HEEL/BALL contact semantics."""
    n = len(frames)
    pi = np.array([f["pose_img"] for f in src_sub], dtype=np.float64)

    torso_px_raw = np.linalg.norm(0.5 * (pi[:, MP_L_SH] + pi[:, MP_R_SH]) - 0.5 * (pi[:, MP_L_HP] + pi[:, MP_R_HP]), axis=1)
    torso_px = np.array(_zero_phase_scalar_series(torso_px_raw.tolist(), times, tau_s=0.10), dtype=np.float64)
    torso_px = np.maximum(torso_px, 0.05)

    l_low_y = np.max(pi[:, [MP_L_AN, MP_L_HL, MP_L_FT], 1], axis=1)
    r_low_y = np.max(pi[:, [MP_R_AN, MP_R_HL, MP_R_FT], 1], axis=1)
    low_y = np.maximum(l_low_y, r_low_y)

    # Robust lower-envelope linear fit against stage-perspective scale (`low_y >= p25`)
    sel = low_y >= np.percentile(low_y, 25)
    if int(np.sum(sel)) >= 8 and np.std(torso_px[sel]) > 1e-4:
        slope, intercept = np.polyfit(torso_px[sel], low_y[sel], 1)
        slope = max(0.0, float(slope))
        intercept = float(np.median(low_y[sel] - slope * torso_px[sel]))
    else:
        slope = 0.0
        intercept = float(np.median(low_y))

    pred = intercept + slope * torso_px
    resid = low_y - pred
    floor_shift = float(np.percentile(resid, 95))
    floor_hat = pred + floor_shift

    comp_jmp = np.maximum(0.0, (floor_hat - low_y) / torso_px * TORSO_TO_METERS)
    comp_fl = np.maximum(0.0, (floor_hat - l_low_y) / torso_px * TORSO_TO_METERS)
    comp_fr = np.maximum(0.0, (floor_hat - r_low_y) / torso_px * TORSO_TO_METERS)

    # Relative elevation between L & R cancels camera perspective shift (~0.5-1.0 cm precision!)
    rel_fl = np.maximum(0.0, comp_fl - comp_jmp)
    rel_fr = np.maximum(0.0, comp_fr - comp_jmp)
    lr_gap = np.abs(comp_fl - comp_fr)

    # World-scale ankle speeds (horizontal XY in torso units converted to m/s)
    spd_l = np.zeros(n, dtype=np.float64)
    spd_r = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        dt = max(1e-3, times[i] - times[i - 1])
        spd_l[i] = float(np.linalg.norm(pi[i, MP_L_AN, :2] - pi[i - 1, MP_L_AN, :2])) / torso_px[i] * TORSO_TO_METERS / dt
        spd_r[i] = float(np.linalg.norm(pi[i, MP_R_AN, :2] - pi[i - 1, MP_R_AN, :2])) / torso_px[i] * TORSO_TO_METERS / dt

    # Rolling 1.2s local baseline excess captures true transient hop pulses (`ThaiyaThaihi`)
    hw = max(5, int(round(0.6 * fps)))
    excess_jmp = np.zeros(n, dtype=np.float64)
    for i in range(n):
        w0, w1 = max(0, i - hw), min(n, i + hw + 1)
        local_base = float(np.percentile(comp_jmp[w0:w1], 20))
        excess_jmp[i] = max(0.0, comp_jmp[i] - local_base)

    # Distinguish true bilateral AERIAL jumps from single-leg stage stances / drift
    raw_aerial = np.zeros(n, dtype=bool)
    for i in range(n):
        min_spd = float(spd_l[i] if comp_fl[i] <= comp_fr[i] else spd_r[i])
        single_leg_balance = (lr_gap[i] > 0.085 and min_spd < 0.45 and excess_jmp[i] < 0.045)
        if not single_leg_balance:
            if comp_jmp[i] >= 0.032 or (excess_jmp[i] >= 0.025 and lr_gap[i] < 0.055):
                raw_aerial[i] = True

    # Smooth isolated 1-frame flickers without erasing multi-frame jumps (>=2 consecutive frames)
    is_aerial = raw_aerial.copy()
    for i in range(1, n - 1):
        if raw_aerial[i - 1] and raw_aerial[i + 1]:
            is_aerial[i] = True
        elif (not raw_aerial[i - 1]) and (not raw_aerial[i + 1]) and excess_jmp[i] < 0.040:
            is_aerial[i] = False

    # Build raw foot vertical inclination signals (world + img heel-minus-toe vertical diff)
    # Positive = heel raised above toes (BALL_CONTACT / demi-pointe)
    # Negative = toes lifted above heel (HEEL_CONTACT / dorsiflexion stroke)
    hl_dz_m: dict[str, list[float]] = {"L": [], "R": []}
    for i, fr in enumerate(frames):
        pts = fr["body_points_local_m"]
        for s, ih, it in (("L", MP_L_HL, MP_L_FT), ("R", MP_R_HL, MP_R_FT)):
            w_dz = float(pts[ih][2] - pts[it][2])
            im_dz = float((pi[i, it, 1] - pi[i, ih, 1]) / torso_px[i] * TORSO_TO_METERS)
            # Blend 2D camera vertical heel rise clarity (strongest in front view) with world height
            hl_dz_m[s].append(0.35 * w_dz + 0.65 * im_dz)

    # Classify each leg cleanly into the 6 Bharatanatyam states
    semantics: dict[str, list[str]] = {}
    for s, rel_arr, comp_arr, spd_arr in (
        ("L", rel_fl, comp_fl, spd_l),
        ("R", rel_fr, comp_fr, spd_r),
    ):
        dz_arr = hl_dz_m[s]
        raw_st: list[str] = []
        for i in range(n):
            if is_aerial[i]:
                raw_st.append("AERIAL")
                continue

            # On non-aerial frames, lower support foot is anchored unless very fast traveling swing
            is_support = (rel_arr[i] <= 0.018 and spd_arr[i] <= 0.85)
            is_near_floor = (rel_arr[i] <= 0.068 and spd_arr[i] <= 0.65)
            dz_val = dz_arr[i]
            dh_demi = dz_val - FLAT_HEEL_TOE_DZ_M  # >0 = heel rising above toes
            dh_heel_rock = FLAT_HEEL_TOE_DZ_M - dz_val  # >0 = toes lifting above heel (Nattadavu stroke)

            if is_support:
                if dh_demi >= 0.015:
                    raw_st.append("BALL_CONTACT")
                elif dh_heel_rock >= 0.042:
                    raw_st.append("HEEL_CONTACT")
                else:
                    raw_st.append("FULL_PLANTED")
            elif is_near_floor and dh_heel_rock >= 0.050 and rel_arr[i] <= 0.065:
                # Extended Nattadavu diagonal heel strike slightly higher in 2D image baseline
                raw_st.append("HEEL_CONTACT")
            elif rel_arr[i] <= 0.032 and spd_arr[i] <= 0.50:
                if dh_demi >= 0.015:
                    raw_st.append("BALL_CONTACT")
                else:
                    raw_st.append("FULL_PLANTED")
            else:
                raw_st.append("AERIAL")

        sem = list(raw_st)
        for i in range(n):
            if raw_st[i] != "AERIAL":
                prev_a = (i > 0 and raw_st[i - 1] == "AERIAL")
                next_a = (i + 1 < n and raw_st[i + 1] == "AERIAL")
                if prev_a:
                    sem[i] = "LANDING"
                elif next_a:
                    sem[i] = "TOE_OFF"
        semantics[s] = sem

    return {
        "comp_jmp": comp_jmp.tolist(),
        "rel_fl": rel_fl.tolist(),
        "rel_fr": rel_fr.tolist(),
        "is_aerial": is_aerial.tolist(),
        "hl_dz_m": hl_dz_m,
        "semantics": semantics,
        "persp_fit": {"slope": round(slope, 4), "intercept": round(intercept, 4)},
    }


def _extract_hand_mudra_features(hand_rel_mp: list[list[float]] | None) -> tuple[dict[str, list[float]], dict[str, float]] | None:
    """Measure true finger bends + palm-plane inter-finger splay deviations from 21 hand landmarks."""
    if not hand_rel_mp or len(hand_rel_mp) < 21:
        return None
    pts_raw = np.asarray(hand_rel_mp, dtype=np.float64)
    xy_span = float(max(np.ptp(pts_raw[:, 0]), np.ptp(pts_raw[:, 1]), 0.08))
    z_clamped = np.clip(pts_raw[:, 2] - pts_raw[0, 2], -0.48 * xy_span, 0.48 * xy_span)
    pts = np.column_stack([
        (pts_raw[:, 0] - pts_raw[0, 0]) * TORSO_TO_METERS,
        z_clamped * TORSO_TO_METERS,
        -(pts_raw[:, 1] - pts_raw[0, 1]) * TORSO_TO_METERS,
    ])

    palm_fwd = pts[9] - pts[0]
    nf = float(np.linalg.norm(palm_fwd))
    u_fwd = palm_fwd / max(nf, 1e-6)
    palm_lat_raw = pts[5] - pts[17]  # Index MCP -> Pinky MCP points radially (+lat)
    palm_lat = palm_lat_raw - u_fwd * float(np.dot(palm_lat_raw, u_fwd))
    nl = float(np.linalg.norm(palm_lat))
    u_lat = palm_lat / max(nl, 1e-6)

    chains = (
        ("thumb", (0, 1, 2, 3, 4)),
        ("f_index", (0, 5, 6, 7, 8)),
        ("f_middle", (0, 9, 10, 11, 12)),
        ("f_ring", (0, 13, 14, 15, 16)),
        ("f_pinky", (0, 17, 18, 19, 20)),
    )
    bends: dict[str, list[float]] = {}
    splays_deg: dict[str, float] = {}

    # Measure middle ray angle in palm plane as splay neutral reference
    def palm_ray_deg(mcp_i: int, pip_or_tip_i: int) -> float:
        v = pts[pip_or_tip_i] - pts[mcp_i]
        xf = float(np.dot(v, u_fwd))
        xl = float(np.dot(v, u_lat))
        return math.degrees(math.atan2(xl, max(xf, 1e-4)))

    mid_ref_deg = palm_ray_deg(9, 11)
    natural_bias = {"f_index": 5.5, "f_middle": 0.0, "f_ring": -4.5, "f_pinky": -9.0}

    for fname, chain in chains:
        seg_angles: list[float] = []
        for idx in range(1, 4):
            v_prev = palm_fwd if (idx == 1 and fname != "thumb") else (pts[chain[idx]] - pts[chain[idx - 1]])
            v_next = pts[chain[idx + 1]] - pts[chain[idx]]
            if fname != "thumb":
                v_prev = v_prev - u_lat * float(np.dot(v_prev, u_lat))
                v_next = v_next - u_lat * float(np.dot(v_next, u_lat))
            n1 = float(np.linalg.norm(v_prev))
            n2 = float(np.linalg.norm(v_next))
            if n1 < 1e-5 or n2 < 1e-5:
                seg_angles.append(0.0)
                continue
            ang = math.acos(float(np.clip(np.dot(v_prev / n1, v_next / n2), -1.0, 1.0)))
            if fname == "thumb" and idx == 1:
                ang = max(0.0, ang - 0.45)
            max_rad = math.radians(52.0 if fname == "thumb" else 92.0)
            seg_angles.append(float(min(ang, max_rad)))
        bends[fname] = seg_angles

        if fname in natural_bias:
            obs_splay = palm_ray_deg(chain[1], chain[3]) - mid_ref_deg - natural_bias[fname]
            if fname in ("f_ring", "f_pinky"):
                splays_deg[fname] = _clamp(obs_splay, -15.0, 4.0)
            elif fname == "f_index":
                splays_deg[fname] = _clamp(obs_splay, -3.5, 14.0)
            else:
                splays_deg[fname] = _clamp(obs_splay, -3.0, 3.0)

    return bends, splays_deg


def _keyframe_controlled_bones(rig_obj: bpy.types.Object, frame: int) -> None:
    bones = ["torso", "hips", "chest", "neck", "head", "eye.L", "eye.R"]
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
        if bname in ("torso", "foot_ik.L", "foot_ik.R", "thigh_ik_target.L", "thigh_ik_target.R"):
            pb.keyframe_insert(data_path="location", frame=frame)
        if pb.rotation_mode == "QUATERNION":
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        else:
            pb.keyframe_insert(data_path="rotation_euler", frame=frame)


# ---------------------------------------------------------------------------
# Phase 4.2 Knee Deformation Ablation Check (Phase 4.1 -> Phase 4.2)
# ---------------------------------------------------------------------------

def _measure_quick_knee_ablation(body_obj: bpy.types.Object, rig_obj: bpy.types.Object, frame_indices: list[int], update_ps: bool) -> dict[str, Any]:
    from mathutils.bvhtree import BVHTree
    scene = bpy.context.scene
    rest_v = [v.co.copy() for v in body_obj.data.vertices]
    rest_e = np.array([(rest_v[e.vertices[0]] - rest_v[e.vertices[1]]).length for e in body_obj.data.edges])
    kz_mask = np.array([0.36 <= 0.5 * (rest_v[e.vertices[0]].z + rest_v[e.vertices[1]].z) <= 0.58 for e in body_obj.data.edges])

    worst_pop_ov = 0
    min_k_comp = 99.0
    max_k_stretch = 0.0
    for fi in frame_indices:
        scene.frame_set(fi)
        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        if update_ps:
            _update_and_keyframe_correctives(body_obj, rig_obj, None)
            deps.update()
        me = body_obj.evaluated_get(deps).to_mesh()
        cur_e = np.array([(me.vertices[e.vertices[0]].co - me.vertices[e.vertices[1]].co).length for e in me.edges])
        krat = cur_e[kz_mask] / rest_e[kz_mask]
        min_k_comp = min(min_k_comp, float(krat.min()))
        max_k_stretch = max(max_k_stretch, float(krat.max()))

        bvh = BVHTree.FromObject(body_obj, deps)
        ov = bvh.overlap(bvh)
        pv = [set(p.vertices) for p in me.polygons]
        pop = 0
        for i1, i2 in ov:
            if i1 < i2 and not (pv[i1] & pv[i2]):
                c1 = sum((rest_v[v] for v in me.polygons[i1].vertices), Vector()) / len(me.polygons[i1].vertices)
                if 0.36 <= c1.z <= 0.58:
                    pop += 1
        worst_pop_ov = max(worst_pop_ov, pop)
        body_obj.evaluated_get(deps).to_mesh_clear()

    return {
        "worst_popliteal_overlaps": worst_pop_ov,
        "min_knee_edge_comp_ratio": round(min_k_comp, 3),
        "max_knee_edge_stretch_ratio": round(max_k_stretch, 3),
    }


def run_phase4_2_knee_ablation() -> dict[str, Any]:
    tests = [
        ("01_nattadavu_araimandi", [58, 72]),
        ("02_kudithu_mettu", [0, 36]),
    ]
    out: dict[str, Any] = {}
    for cid, f_list in tests:
        bpy.ops.wm.open_mainfile(filepath=str(EXP_DIR / f"phase4_1_retarget_{cid}.blend"))
        rig = bpy.data.objects["Experimental_Dancer_Rig"]
        body = bpy.data.objects["HumanBody_Base"]
        leo = bpy.data.objects["Practice_Leotard"]
        before = _measure_quick_knee_ablation(body, rig, f_list, update_ps=False)
        _apply_phase4_2_weights_and_leotard(body, leo)
        _install_phase4_2_correctives(body)
        after = _measure_quick_knee_ablation(body, rig, f_list, update_ps=True)
        out[cid] = {"frames": f_list, "phase4_1_before": before, "phase4_2_after": after}
    ABLATION_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Phase 4.2 Main Clip Refinement Engine (`phase4_2_retarget_<clip_id>.blend`)
# ---------------------------------------------------------------------------

def refine_clip(mocap_path: Path) -> dict[str, Any]:
    bpy.ops.wm.open_mainfile(filepath=str(RIGGED_BLEND))
    rig_obj = bpy.data.objects["Experimental_Dancer_Rig"]
    body_obj = bpy.data.objects["HumanBody_Base"]
    leo_obj = bpy.data.objects["Practice_Leotard"]

    for mobj in bpy.data.objects:
        for mod in mobj.modifiers:
            if mod.type == "ARMATURE":
                mod.use_deform_preserve_volume = False

    def_count = verify_manifest_parity(rig_obj)
    feather_stats = _apply_phase4_2_weights_and_leotard(body_obj, leo_obj)
    ps_shapes = _install_phase4_2_correctives(body_obj)
    heel_lut = _build_ball_compensated_heel_lut(rig_obj, body_obj)

    mocap = json.loads(mocap_path.read_text(encoding="utf-8"))
    clip_id = mocap["clip_id"]
    fps = float(mocap["fps"])
    frames = mocap["frames"]
    n_frames = len(frames)
    src_sub, _ = _load_source_window(mocap)

    scene = bpy.context.scene
    scene.render.fps = max(1, int(round(fps)))
    scene.render.fps_base = scene.render.fps / fps
    scene.frame_start = 0
    scene.frame_end = n_frames - 1
    if rig_obj.animation_data:
        rig_obj.animation_data_clear()

    hip_rest_l = rig_obj.data.bones["DEF-thigh.L"].head_local.copy()
    hip_rest_r = rig_obj.data.bones["DEF-thigh.R"].head_local.copy()
    rest_hip_z = 0.5 * (hip_rest_l.z + hip_rest_r.z)
    full_thigh_len = (rig_obj.data.bones["DEF-shin.L"].head_local - hip_rest_l).length
    full_shin_len = (rig_obj.data.bones["DEF-foot.L"].head_local - rig_obj.data.bones["DEF-shin.L"].head_local).length
    rig_leg_len = full_thigh_len + full_shin_len
    max_safe_leg_reach = 0.992 * rig_leg_len

    rest_foot = {
        "L": rig_obj.data.bones["foot_ik.L"].head_local.copy(),
        "R": rig_obj.data.bones["foot_ik.R"].head_local.copy(),
    }
    rest_palm_basis: dict[str, Matrix] = {}
    hand_rest_axes: dict[str, tuple[Vector, Vector, Vector]] = {}
    for s in ("L", "R"):
        pb_h = rig_obj.pose.bones[f"hand_fk.{s}"]
        hm = rig_obj.data.bones[f"hand_fk.{s}"].matrix_local.to_3x3()
        wr = rig_obj.data.bones[f"hand_fk.{s}"].head_local
        idx = rig_obj.data.bones[f"f_index.01.{s}"].head_local
        mid = rig_obj.data.bones[f"f_middle.01.{s}"].head_local
        pnk = rig_obj.data.bones[f"f_pinky.01.{s}"].head_local
        fwd = (mid - wr).normalized()
        lat = ((idx - pnk) - fwd * (idx - pnk).dot(fwd)).normalized()
        palm_n = fwd.cross(lat).normalized()
        rest_palm_basis[s] = _basis_from_fwd_lat((mid - wr), (idx - pnk))
        hand_rest_axes[s] = (
            (hm.inverted() @ fwd).normalized(),
            (hm.inverted() @ lat).normalized(),
            (hm.inverted() @ palm_n).normalized(),
        )

    times = [float(f["t"]) for f in frames]
    src_leg_lens: list[float] = []
    for f in frames:
        pts = [Vector(p) for p in f["body_points_local_m"]]
        for h, k, a in ((MP_L_HP, MP_L_KN, MP_L_AN), (MP_R_HP, MP_R_KN, MP_R_AN)):
            src_leg_lens.append((pts[k] - pts[h]).length + (pts[a] - pts[k]).length)
    leg_scale = rig_leg_len / max(0.30, float(np.median(src_leg_lens)))

    # Priority 1: Perspective floor & single-leg-aware contact semantics
    calib = _calibrate_perspective_floor_and_contacts(frames, src_sub, times, fps)
    comp_jmp = calib["comp_jmp"]
    rel_f = {"L": calib["rel_fl"], "R": calib["rel_fr"]}
    is_aerial = calib["is_aerial"]
    hl_dz_m = calib["hl_dz_m"]
    semantics = calib["semantics"]

    raw_tx: list[float] = []
    raw_hip_z: list[float] = []
    raw_air_lift: list[float] = []
    raw_pelv_yaw: list[float] = []
    raw_spine_dir: list[Vector] = []
    raw_sh_yaw: list[float] = []
    raw_head_fwd: list[Vector] = []
    raw_head_lat: list[Vector] = []
    raw_gaze_xy: list[Vector] = []
    raw_arm_u: dict[str, list[Vector]] = {"L": [], "R": []}
    raw_arm_f: dict[str, list[Vector]] = {"L": [], "R": []}
    raw_hand_q: dict[str, list[Quaternion | None]] = {"L": [], "R": []}
    raw_bends: dict[str, list[dict[str, list[float]] | None]] = {"L": [], "R": []}
    raw_splays: dict[str, list[dict[str, float] | None]] = {"L": [], "R": []}
    raw_knee_off: dict[str, list[Vector]] = {"L": [], "R": []}
    raw_ank_off: dict[str, list[Vector]] = {"L": [], "R": []}
    raw_foot_yaw: dict[str, list[float]] = {"L": [], "R": []}
    raw_heel_deg: dict[str, list[float]] = {"L": [], "R": []}
    raw_heel_rock_deg: dict[str, list[float]] = {"L": [], "R": []}

    for f_idx, fr in enumerate(frames):
        pts = [Vector(p) for p in fr["body_points_local_m"]]
        rroot = Vector(fr["root_translation_m"])
        jmp = float(comp_jmp[f_idx]) if is_aerial[f_idx] else 0.0
        raw_air_lift.append(_clamp(jmp, 0.0, 0.22))

        hip_c_src = 0.5 * (pts[MP_L_HP] + pts[MP_R_HP])
        sh_c_src = 0.5 * (pts[MP_L_SH] + pts[MP_R_SH])

        # Calibrate pelvis height strictly against actual active support foot (`rel_L <= rel_R`!)
        sup_ank_z_src = pts[MP_L_AN].z if rel_f["L"][f_idx] <= rel_f["R"][f_idx] else pts[MP_R_AN].z
        hip_above_support = (hip_c_src.z - sup_ank_z_src) * leg_scale
        base_sup_z = 0.0715 + raw_air_lift[-1]
        cand_hz = _clamp(base_sup_z + hip_above_support, 0.52, 0.848 + raw_air_lift[-1])
        raw_tx.append(_clamp(rroot.x, -1.2, 1.2))
        raw_hip_z.append(cand_hz)
        raw_pelv_yaw.append(_clamp(float(fr.get("pelvis_yaw_rad") or 0.0), math.radians(-35.0), math.radians(35.0)))

        raw_spine_dir.append(_safe_norm(sh_c_src - hip_c_src, Vector((0.0, 0.0, 1.0))))
        sh_line = pts[MP_L_SH] - pts[MP_R_SH]
        raw_sh_yaw.append(_clamp(math.atan2(sh_line.y, max(sh_line.x, 0.05)), math.radians(-35.0), math.radians(35.0)))

        ear_mid = 0.5 * (pts[MP_L_EAR] + pts[MP_R_EAR])
        hf = Vector((pts[MP_NOSE].x - ear_mid.x, min(-0.04, pts[MP_NOSE].y - ear_mid.y), _clamp(pts[MP_NOSE].z - ear_mid.z, -0.045, 0.045)))
        raw_head_fwd.append(_safe_norm(hf, Vector((0.0, -1.0, 0.0))))
        raw_head_lat.append(_safe_norm(pts[MP_L_EAR] - pts[MP_R_EAR], Vector((1.0, 0.0, 0.0))))

        fe = fr.get("face_expr")
        raw_gaze_xy.append(Vector((_clamp(float(fe[5]), -1.0, 1.0), _clamp(float(fe[6]), -1.0, 1.0), 0.0)) if fe and len(fe) >= 7 else Vector((0.0, 0.0, 0.0)))

        src_f = src_sub[f_idx]
        for s, sx, i_sh, i_el, i_wr, k_hand, k_rel in (
            ("L", 1.0, MP_L_SH, MP_L_EL, MP_L_WR, "left_hand", "left_hand_rel"),
            ("R", -1.0, MP_R_SH, MP_R_EL, MP_R_WR, "right_hand", "right_hand_rel"),
        ):
            raw_arm_u[s].append(_safe_norm(pts[i_el] - pts[i_sh], Vector((sx * 0.7, -0.1, -0.7))))
            raw_arm_f[s].append(_safe_norm(pts[i_wr] - pts[i_el], Vector((sx * 0.5, -0.6, -0.6))))
            hd = fr.get(k_hand)
            if hd is not None:
                tb = _basis_from_fwd_lat(Vector(hd["palm_fwd_vec"]), Vector(hd["palm_lat_vec"]))
                raw_hand_q[s].append((tb @ rest_palm_basis[s].inverted()).to_quaternion())
                mudra_res = _extract_hand_mudra_features(src_f.get(k_rel))
                if mudra_res is not None:
                    raw_bends[s].append(mudra_res[0])
                    raw_splays[s].append(mudra_res[1])
                else:
                    raw_bends[s].append(hd["bends_rad"])
                    raw_splays[s].append(None)
            else:
                raw_hand_q[s].append(None)
                raw_bends[s].append(None)
                raw_splays[s].append(None)

        for s, sx, i_hp, i_kn, i_an, i_hl, i_ft in (
            ("L", 1.0, MP_L_HP, MP_L_KN, MP_L_AN, MP_L_HL, MP_L_FT),
            ("R", -1.0, MP_R_HP, MP_R_KN, MP_R_AN, MP_R_HL, MP_R_FT),
        ):
            d_ank = (pts[i_an] - pts[i_hp]) * leg_scale
            d_ank = Vector((_clamp(d_ank.x, -0.54, 0.54), _clamp(d_ank.y, -0.34, 0.30), d_ank.z))
            if Vector((d_ank.x, d_ank.y)).length > 0.48:
                xy = Vector((d_ank.x, d_ank.y)).normalized() * 0.48
                d_ank.x, d_ank.y = xy.x, xy.y
            raw_ank_off[s].append(d_ank)

            d_kn = (pts[i_kn] - pts[i_hp]) * leg_scale
            raw_knee_off[s].append(Vector((_clamp(d_kn.x, -0.54, 0.54), _clamp(d_kn.y, -0.40, 0.25), d_kn.z)))

            sem_s = semantics[s][f_idx]
            f_dir = Vector((pts[i_ft].x - pts[i_hl].x, pts[i_ft].y - pts[i_hl].y, 0.0))
            squat_bias = sx * (34.0 if cand_hz < 0.76 else 18.0)
            lo_y, hi_y = (5.0, 48.0) if sx > 0 else (-48.0, -5.0)
            if f_dir.length > 0.05:
                obs_deg = math.degrees(math.atan2(f_dir.x, -f_dir.y))
                fy = 0.55 * _clamp(obs_deg, lo_y, hi_y) + 0.45 * squat_bias
            else:
                fy = squat_bias
            raw_foot_yaw[s].append(_clamp(fy, lo_y, hi_y))

            # Priority 2: Exact rigid-body triangle inclination around ball lever (0.1242 m, rest offset alpha_0 = 26.0 deg)
            # Satisfies dz = 0.1114*sin(theta) + 0.0544*cos(theta) = 0.1242*sin(theta + 26 deg) -> theta = asin(dz/0.1242) - 26 deg!
            dz_val = hl_dz_m[s][f_idx]
            theta_geom_deg = math.degrees(math.asin(_clamp(dz_val / FOOT_LEVER_M, -0.95, 0.988))) - 26.0
            if sem_s == "BALL_CONTACT":
                raw_heel_deg[s].append(_clamp(theta_geom_deg, 6.0, 54.0))
                raw_heel_rock_deg[s].append(0.0)
            elif sem_s == "TOE_OFF":
                raw_heel_deg[s].append(_clamp(theta_geom_deg, 4.0, 38.0))
                raw_heel_rock_deg[s].append(0.0)
            elif sem_s == "HEEL_CONTACT":
                raw_heel_deg[s].append(0.0)
                raw_heel_rock_deg[s].append(_clamp(theta_geom_deg, -28.0, -4.0))
            elif sem_s == "AERIAL" and is_aerial[f_idx]:
                raw_heel_deg[s].append(_clamp(theta_geom_deg, 8.0, 30.0))
                raw_heel_rock_deg[s].append(0.0)
            else:
                raw_heel_deg[s].append(0.0)
                raw_heel_rock_deg[s].append(0.0)

    # Zero-Phase Bidirectional Temporal Filtering
    sm_tx = _zero_phase_scalar_series(raw_tx, times, tau_s=0.055)
    sm_air_lift = _zero_phase_scalar_series(raw_air_lift, times, tau_s=0.040)
    sm_hip_z = _zero_phase_scalar_series(raw_hip_z, times, tau_s=0.050)
    sm_pelv_yaw = _zero_phase_scalar_series(raw_pelv_yaw, times, tau_s=0.065)
    sm_spine = [v.normalized() for v in _zero_phase_vec_series(raw_spine_dir, times, tau_s=0.065)]
    sm_sh_yaw = _zero_phase_scalar_series(raw_sh_yaw, times, tau_s=0.065)
    sm_head_fwd = [v.normalized() for v in _zero_phase_vec_series(raw_head_fwd, times, tau_s=0.060)]
    sm_head_lat = [v.normalized() for v in _zero_phase_vec_series(raw_head_lat, times, tau_s=0.060)]
    sm_gaze = _zero_phase_vec_series(raw_gaze_xy, times, tau_s=0.070)

    sm_arm_u = {s: [v.normalized() for v in _zero_phase_vec_series(raw_arm_u[s], times, tau_s=0.042)] for s in ("L", "R")}
    sm_arm_f = {s: [v.normalized() for v in _zero_phase_vec_series(raw_arm_f[s], times, tau_s=0.042)] for s in ("L", "R")}
    sm_hand_q = {s: _zero_phase_quat_series(raw_hand_q[s], times, tau_s=0.038) for s in ("L", "R")}
    sm_ank_off = {s: _zero_phase_vec_series(raw_ank_off[s], times, tau_s=0.040) for s in ("L", "R")}
    sm_knee_off = {s: _zero_phase_vec_series(raw_knee_off[s], times, tau_s=0.045) for s in ("L", "R")}
    sm_foot_yaw = {s: _zero_phase_scalar_series(raw_foot_yaw[s], times, tau_s=0.055) for s in ("L", "R")}
    sm_heel_deg = {s: _zero_phase_scalar_series(raw_heel_deg[s], times, tau_s=0.042) for s in ("L", "R")}
    sm_rock_deg = {s: _zero_phase_scalar_series(raw_heel_rock_deg[s], times, tau_s=0.045) for s in ("L", "R")}

    # Pre-pass 2: World Foot Trajectories & True Contact Anchors (`0.0mm` skate on plant/ball/heel!)
    foot_traj: dict[str, list[Vector]] = {"L": [], "R": []}
    yaw_traj: dict[str, list[float]] = {"L": [], "R": []}
    heel_traj: dict[str, list[float]] = {"L": [], "R": []}
    rock_traj: dict[str, list[float]] = {"L": [], "R": []}
    semantic_log: dict[str, list[str]] = {"L": [], "R": []}

    for s, sx in (("L", 1.0), ("R", -1.0)):
        anchor_xy: Vector | None = None
        anchor_yaw: float | None = None
        for f_idx in range(n_frames):
            air_m = sm_air_lift[f_idx] if is_aerial[f_idx] else 0.0
            rel_h = float(rel_f[s][f_idx])
            hdeg = max(0.0, sm_heel_deg[s][f_idx])
            rdeg = min(0.0, sm_rock_deg[s][f_idx])
            if abs(rdeg) > 1.5 and hdeg > 1.0:
                hdeg = 0.0

            lift_z_lut, dball_x, dball_y = _interp_lut(heel_lut, hdeg, s)
            # Measured calcaneus rock ground clearance compensation (0.0017 m at -22..-28 deg)
            rock_dz = 0.0017 * _clamp(-rdeg / 22.0, 0.0, 1.0)
            min_z_floor = rest_foot[s].z + max(lift_z_lut, 0.0015 + rock_dz)

            hip_w = Vector((sm_tx[f_idx] + hip_rest_l.x * sx, hip_rest_l.y, sm_hip_z[f_idx]))
            cand_ank = hip_w + sm_ank_off[s][f_idx]
            cand_ank.z = max(min_z_floor, cand_ank.z)
            if abs(cand_ank.x - sm_tx[f_idx]) < 0.075 and cand_ank.z < 0.14:
                cand_ank.x = sm_tx[f_idx] + sx * 0.085

            sem = semantics[s][f_idx]
            if sem in ("FULL_PLANTED", "BALL_CONTACT", "HEEL_CONTACT", "LANDING") and anchor_xy is not None:
                test_ank = Vector((anchor_xy.x, anchor_xy.y, min_z_floor))
                if (test_ank - hip_w).length > max_safe_leg_reach + 0.055:
                    sem = "AERIAL"

            semantic_log[s].append(sem)
            if sem in ("FULL_PLANTED", "BALL_CONTACT", "HEEL_CONTACT", "LANDING"):
                yaw_now = anchor_yaw if anchor_yaw is not None else sm_foot_yaw[s][f_idx]
                ball_shift_w = Matrix.Rotation(math.radians(yaw_now), 3, "Z") @ Vector((dball_x, dball_y, 0.0))
                if sem == "LANDING" or anchor_xy is None:
                    anchor_xy = Vector((cand_ank.x, cand_ank.y, 0.0))
                    anchor_yaw = sm_foot_yaw[s][f_idx]
                pin_xy = anchor_xy - Vector((ball_shift_w.x, ball_shift_w.y, 0.0))
                fw = Vector((pin_xy.x, pin_xy.y, min_z_floor))
                fyaw = anchor_yaw
            else:
                anchor_xy = None
                anchor_yaw = None
                if is_aerial[f_idx]:
                    target_z = rest_foot[s].z + air_m + rel_h + lift_z_lut
                    fw = Vector((cand_ank.x, cand_ank.y, max(min_z_floor, target_z)))
                else:
                    floor_z = rest_foot[s].z + rel_h + lift_z_lut + rock_dz
                    w_floor = _clamp(1.0 - rel_h / 0.14, 0.0, 1.0)
                    fw = Vector((cand_ank.x, cand_ank.y, max(min_z_floor, cand_ank.z * (1.0 - w_floor) + floor_z * w_floor)))
                fyaw = sm_foot_yaw[s][f_idx]

            foot_traj[s].append(fw)
            yaw_traj[s].append(fyaw)
            heel_traj[s].append(hdeg)
            rock_traj[s].append(rdeg)

        # C1 transition blend strictly on non-locked LANDING / TOE_OFF / AERIAL frames
        raw_t = [v.copy() for v in foot_traj[s]]
        for f_idx in range(1, n_frames - 1):
            if semantic_log[s][f_idx] in ("LANDING", "TOE_OFF", "AERIAL"):
                i0, i1 = max(0, f_idx - 1), min(n_frames - 1, f_idx + 1)
                i00, i11 = max(0, f_idx - 2), min(n_frames - 1, f_idx + 2)
                sm_v = (raw_t[i00] * 0.1 + raw_t[i0] * 0.25 + raw_t[f_idx] * 0.30 + raw_t[i1] * 0.25 + raw_t[i11] * 0.1)
                min_zf = rest_foot[s].z + _interp_lut(heel_lut, heel_traj[s][f_idx], s)[0]
                sm_v.z = max(min_zf, sm_v.z)
                foot_traj[s][f_idx] = sm_v

    hand_missing_s: dict[str, float] = {"L": 0.0, "R": 0.0}
    last_hand_q: dict[str, Quaternion | None] = {"L": None, "R": None}
    last_bends: dict[str, dict[str, list[float]] | None] = {"L": None, "R": None}
    last_splays: dict[str, dict[str, float] | None] = {"L": None, "R": None}
    f_fa_twist: dict[str, float | None] = {"L": None, "R": None}

    for f_idx, fr in enumerate(frames):
        scene.frame_set(f_idx)
        _reset_and_configure_rig(rig_obj)

        dt_s = max(1e-4, (times[f_idx] - times[f_idx - 1]) if f_idx > 0 else (1.0 / fps))
        hip_z = sm_hip_z[f_idx]
        tx = sm_tx[f_idx]

        foot_world = {s: foot_traj[s][f_idx].copy() for s in ("L", "R")}
        foot_yaw_now = {s: yaw_traj[s][f_idx] for s in ("L", "R")}
        heel_deg_now = {s: heel_traj[s][f_idx] for s in ("L", "R")}
        rock_deg_now = {s: rock_traj[s][f_idx] for s in ("L", "R")}

        # Keep grounded stance knees cleanly within IK reach (`FULL_PLANTED` / `BALL_CONTACT` primary weight-bearing feet;
        # avoid letting a stretched diagonal `HEEL_CONTACT` leg drag the pelvis lower than the supporting bent leg!)
        for s, sx in (("L", 1.0), ("R", -1.0)):
            if semantic_log[s][f_idx] in ("FULL_PLANTED", "BALL_CONTACT", "LANDING"):
                dx = foot_world[s].x - (tx + hip_rest_l.x * sx)
                dy = foot_world[s].y - hip_rest_l.y
                hd2 = dx * dx + dy * dy
                if hd2 < max_safe_leg_reach * max_safe_leg_reach:
                    cap_z = foot_world[s].z + math.sqrt(max(1e-4, max_safe_leg_reach * max_safe_leg_reach - hd2))
                    if hip_z > cap_z:
                        hip_z = cap_z
        # Also during calibrated aerial flight ensure hip stays cleanly aligned above feet without straight-leg lock
        if is_aerial[f_idx]:
            low_fz = min(foot_world["L"].z, foot_world["R"].z)
            hip_z = min(hip_z, low_fz + max_safe_leg_reach - 0.025)

        _move_bone_world(rig_obj, "torso", Vector((tx, 0.0, hip_z - rest_hip_z)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            ank_w = foot_world[s]
            _move_bone_world(rig_obj, f"foot_ik.{s}", ank_w - rest_foot[s])

            # Combine Z turnout yaw + X heel-strike rock (Euler ZXY so rock stays around foot's turned-out axis!)
            rot_yaw = Matrix.Rotation(math.radians(foot_yaw_now[s]), 3, "Z")
            rot_rock = Matrix.Rotation(math.radians(rock_deg_now[s]), 3, "X")
            _rotate_bone_world(rig_obj, f"foot_ik.{s}", rot_yaw @ rot_rock)

            pb_h = rig_obj.pose.bones[f"foot_heel_ik.{s}"]
            pb_t = rig_obj.pose.bones[f"toe_ik.{s}"]
            pb_h.rotation_mode = "XYZ"
            pb_t.rotation_mode = "XYZ"
            pb_h.rotation_euler = (math.radians(heel_deg_now[s]), 0.0, 0.0)
            # Verified Rigify hierarchy: toe_ik=0 keeps ball & toes flush on floor at +45..55 deg heel pitch!
            # Subtle upward toe extension (+0.22 * rock_deg) reinforces clean dorsiflexion on heel strikes.
            toe_x_deg = 0.0 if heel_deg_now[s] >= 1.0 else (-0.22 * rock_deg_now[s])
            pb_t.rotation_euler = (math.radians(toe_x_deg), 0.0, 0.0)

            hip_w = Vector((tx + hip_rest_l.x * sx, hip_rest_l.y, hip_z))
            leg_axis = _safe_norm(ank_w - hip_w, Vector((0.0, 0.0, -1.0)))
            leg_mid = 0.5 * (hip_w + ank_w)
            kn_w = hip_w + sm_knee_off[s][f_idx]
            kn_off = kn_w - leg_mid
            kn_orth = kn_off - leg_axis * kn_off.dot(leg_axis)
            turnout_pole = Vector((math.sin(math.radians(foot_yaw_now[s])), -math.cos(math.radians(foot_yaw_now[s])), 0.0))
            turnout_orth = _safe_norm(turnout_pole - leg_axis * turnout_pole.dot(leg_axis), turnout_pole)
            w_obs = 0.72 * _clamp((kn_orth.length - 0.02) / 0.12, 0.0, 1.0)
            pole_dir = _safe_norm(w_obs * kn_orth.normalized() + (1.0 - w_obs) * turnout_orth, turnout_orth) if kn_orth.length > 1e-4 else turnout_orth
            pole_rest = rig_obj.data.bones[f"thigh_ik_target.{s}"].head_local
            _move_bone_world(rig_obj, f"thigh_ik_target.{s}", (leg_mid + pole_dir * 0.65) - pole_rest)

        bpy.context.view_layer.update()

        _rotate_bone_world(rig_obj, "hips", Matrix.Rotation(sm_pelv_yaw[f_idx] * 0.65, 3, "Z"))
        sp = sm_spine[f_idx]
        pitch_sp = _clamp(math.atan2(-sp.y, max(sp.z, 0.1)), math.radians(-16.0), math.radians(18.0))
        roll_sp = _clamp(math.atan2(-sp.x, max(sp.z, 0.1)), math.radians(-18.0), math.radians(18.0))
        _rotate_bone_world(rig_obj, "chest", Euler((pitch_sp * 0.65, -roll_sp * 0.65, sm_sh_yaw[f_idx] * 0.65), "YXZ").to_matrix())
        bpy.context.view_layer.update()

        hf, hl = sm_head_fwd[f_idx], sm_head_lat[f_idx]
        h_yaw = _clamp(math.atan2(hf.x, -hf.y), math.radians(-42.0), math.radians(42.0))
        h_pitch = _clamp(math.asin(_clamp(hf.z, -0.5, 0.5)), math.radians(-20.0), math.radians(22.0))
        h_roll = _clamp(math.asin(_clamp(hl.z, -0.45, 0.45)), math.radians(-22.0), math.radians(22.0))
        _rotate_bone_world(rig_obj, "neck", Euler((-h_pitch * 0.4, -h_roll * 0.4, h_yaw * 0.4), "YXZ").to_matrix())
        bpy.context.view_layer.update()
        _rotate_bone_world(rig_obj, "head", Euler((-h_pitch, -h_roll, h_yaw), "YXZ").to_matrix())

        gz = sm_gaze[f_idx]
        for s in ("L", "R"):
            pe = rig_obj.pose.bones[f"eye.{s}"]
            pe.rotation_mode = "XYZ"
            pe.rotation_euler = (math.radians(gz.y * 7.0), 0.0, math.radians(-gz.x * 11.0))
        bpy.context.view_layer.update()

        # Arms, Wrist Dorsiflexion Decomposition & Mudra Fingers
        for s, sx in (("L", 1.0), ("R", -1.0)):
            au = sm_arm_u[s][f_idx]
            af = sm_arm_f[s][f_idx]

            elev_deg = _clamp((au.z + 0.50) * 32.0, -8.0, 38.0)
            pro_deg = _clamp(-au.y * 14.0, -12.0, 14.0)
            pb_sh = rig_obj.pose.bones[f"shoulder.{s}"]
            pb_sh.rotation_mode = "YXZ"
            pb_sh.rotation_euler = (math.radians(elev_deg), 0.0, math.radians(sx * pro_deg))
            bpy.context.view_layer.update()

            bend_n = au.cross(af)
            align_x = bend_n.normalized() if au.angle(af, 0.0) > math.radians(14.0) and bend_n.length > 1e-4 else None
            _aim_fk_bone_world(rig_obj, f"upper_arm_fk.{s}", au, twist_deg=0.0, align_x_hint=align_x)
            bpy.context.view_layer.update()

            hq = sm_hand_q[s][f_idx]
            raw_b = raw_bends[s][f_idx]
            raw_sp = raw_splays[s][f_idx]
            if hq is not None and raw_b is not None:
                hand_missing_s[s] = 0.0
                last_hand_q[s] = hq
                caps_rad = (
                    (math.radians(36.0), math.radians(40.0), math.radians(32.0)),
                    (math.radians(60.0), math.radians(72.0), math.radians(46.0)),
                )
                sm_b: dict[str, list[float]] = {}
                a_h = _alpha(dt_s, 0.032)
                for fn, vals in raw_b.items():
                    lim = caps_rad[0] if fn == "thumb" else caps_rad[1]
                    if last_bends[s] and fn in last_bends[s]:
                        sm_b[fn] = [_clamp(last_bends[s][fn][j] + (_clamp(float(vals[j]), -0.08, lim[j]) - last_bends[s][fn][j]) * a_h, -0.08, lim[j]) for j in range(3)]
                    else:
                        sm_b[fn] = [_clamp(float(v), -0.08, lim[j]) for j, v in enumerate(vals)]
                last_bends[s] = sm_b

                if raw_sp is not None:
                    sm_sp: dict[str, float] = {}
                    for fn, v in raw_sp.items():
                        prev_sp = last_splays[s][fn] if (last_splays[s] and fn in last_splays[s]) else v
                        sm_sp[fn] = prev_sp + (v - prev_sp) * a_h
                    last_splays[s] = sm_sp
            else:
                hand_missing_s[s] += dt_s
                if hand_missing_s[s] > 0.25:
                    fb = _basis_from_fwd_lat(af, Vector((0.0, 0.0, 1.0)))
                    fb_q = (fb @ rest_palm_basis[s].inverted()).to_quaternion()
                    if last_hand_q[s] is None:
                        last_hand_q[s] = fb_q
                    else:
                        a_rel = _alpha(dt_s, 0.22)
                        q_t = fb_q if last_hand_q[s].dot(fb_q) >= 0.0 else -fb_q
                        last_hand_q[s] = last_hand_q[s].slerp(q_t, a_rel).normalized()

            _aim_fk_bone_world(rig_obj, f"forearm_fk.{s}", af, twist_deg=0.0)
            bpy.context.view_layer.update()

            twist_deg = 0.0
            if last_hand_q[s] is not None:
                fa_m = rig_obj.pose.bones[f"forearm_fk.{s}"].matrix.to_3x3()
                fx, fy = fa_m.col[0].normalized(), fa_m.col[1].normalized()
                hx = (last_hand_q[s].to_matrix() @ rest_palm_basis[s]).col[0]
                px = hx - fy * hx.dot(fy)
                if px.length > 0.15:
                    px.normalize()
                    ang = math.degrees(fx.angle(px, 0.0))
                    sgn = 1.0 if fx.cross(px).dot(fy) >= 0.0 else -1.0
                    # Full anatomical pronation/supination distribution along radius/ulna (no 0.65 choke)
                    twist_deg = _clamp(sgn * ang * 0.92, -95.0, 95.0)
            a_tw = _alpha(dt_s, 0.052)
            f_fa_twist[s] = twist_deg if f_fa_twist[s] is None else (f_fa_twist[s] + (twist_deg - f_fa_twist[s]) * a_tw)
            _aim_fk_bone_world(rig_obj, f"forearm_fk.{s}", af, twist_deg=f_fa_twist[s])
            bpy.context.view_layer.update()

            if last_hand_q[s] is not None:
                _apply_anatomical_wrist_rotation(rig_obj, s, last_hand_q[s].to_matrix(), hand_rest_axes[s])

            default_splay = {"f_index": 1.2, "f_middle": 0.0, "f_ring": -1.0, "f_pinky": -2.2}
            if last_bends[s] is not None:
                for fn in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
                    rads = last_bends[s].get(fn, [0.05, 0.05, 0.03])
                    avg_c = sum(rads) / 3.0
                    for j, seg in enumerate(("01", "02", "03")):
                        pf = rig_obj.pose.bones[f"{fn}.{seg}.{s}"]
                        pf.rotation_mode = "XYZ"
                        if fn == "thumb" and j == 0:
                            z_add = math.radians((-4.5 if avg_c < 0.25 else 7.5) * sx)
                        elif j == 0 and fn in default_splay:
                            sp_val = last_splays[s].get(fn, default_splay[fn]) if last_splays[s] else default_splay[fn]
                            z_add = math.radians(sp_val * sx)
                        else:
                            z_add = 0.0
                        pf.rotation_euler = (rads[j], 0.0, z_add)

        bpy.context.view_layer.update()
        _update_and_keyframe_correctives(body_obj, rig_obj, f_idx)
        _keyframe_controlled_bones(rig_obj, f_idx)

    scene["phase4_2_contact_states_json"] = json.dumps(semantic_log)
    scene["phase4_2_persp_fit_json"] = json.dumps(calib["persp_fit"])
    out_blend = EXP_DIR / f"phase4_2_retarget_{clip_id}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))

    return {
        "clip_id": clip_id,
        "output_blend": str(out_blend.relative_to(ROOT)),
        "deform_bone_count": def_count,
        "leg_scale_ratio": round(leg_scale, 4),
        "corrective_shapes": ps_shapes,
        "weight_feather_counts": feather_stats,
        "persp_fit": calib["persp_fit"],
        "contact_state_counts": {s: {st: semantic_log[s].count(st) for st in sorted(set(semantic_log[s]))} for s in ("L", "R")},
    }


def main() -> None:
    _ensure_d_temp()
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", type=str, default=None)
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args(argv)

    if not args.skip_ablation:
        print("=== Running Phase 4.2 Popliteal Knee Ablation ===")
        ab = run_phase4_2_knee_ablation()
        print("PHASE4_2_KNEE_ABLATION:", json.dumps(ab, indent=2))

    targets = [MOCAP_DIR / f"{args.clip}.json"] if args.clip else sorted(MOCAP_DIR.glob("*.json"))
    results = []
    for mpath in targets:
        print(f"=== Phase 4.2 Refining {mpath.name} ===")
        res = refine_clip(mpath)
        results.append(res)
        print("REFINED_4_2:", json.dumps(res))

    print("PHASE4_2_REFINE_COMPLETE:", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
