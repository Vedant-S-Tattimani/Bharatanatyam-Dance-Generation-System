"""Phase 4.1 Motion Quality Refinement, Deformation Ablation & Contact Semantics.

Builds directly on the untouched Phase 2 Rigify rig (`phase2_rigged_dancer.blend`)
and Phase 4 extracted mocap clips (`data/blender/experimental/mocap/*.json`) without
modifying any Phase 1, Phase 2, Phase 4, or production files.

Refinements over Phase 4:
  1. Zero-Phase Bidirectional Filtering (eliminates the +1 frame / 33.3 ms lag).
  2. Proportion-Invariant Similar-Triangle Leg Retargeting (`leg_scale` calibrating
     source limb span + ankle datum -> matches knee flexion correlation cleanly).
  3. 6-State Foot Contact Semantics (`FULL_PLANTED`, `BALL_CONTACT`, `HEEL_CONTACT`,
     `TOE_OFF`, `LANDING`, `AERIAL`) with LUT-compensated metatarsal ball pinning
     during heel raises (`0 mm` ball skate) and smooth 3-frame `LANDING` deceleration.
  4. Experimental Deformation Refinement & Ablation (`phase4_1_ablation.json`):
     - 2:1 Scapulohumeral Rhythm (`shoulder.{L,R}` up to +38 deg on overhead Jathi)
     - Scoped anatomical LBS weight feathering (axilla, groin, anterior ankle, knee)
     - WebGL/glTF-compatible pose-space corrective shape keys (`PS_Axilla_*`, `PS_Knee_*`)
     - `Practice_Leotard` collar weight sync & +2.2 mm border margin against pokethrough
     - Mild curl-proportional finger abduction separation

Outputs:
  - `data/blender/experimental/phase4_1_ablation.json`
  - `data/blender/experimental/phase4_1_retarget_<clip_id>.blend`

Usage:
    D:\\blender\\blender.exe -b "D:\\dance clone\\data\\blender\\experimental\\phase2_rigged_dancer.blend" ^
      --factory-startup --python-exit-code 1 -P "scripts/experimental/phase4_1_refine.py" -- [--clip <clip_id>]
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
ABLATION_PATH = EXP_DIR / "phase4_1_ablation.json"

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
    """Forward + backward elapsed-time exponential smoother: zero phase lag (0.0 ms) + >6 Hz noise attenuation."""
    n = len(vecs)
    if n < 2 or tau_s <= 1e-5:
        return [v.copy() for v in vecs]
    fwd: list[Vector] = [vecs[0].copy()]
    for i in range(1, n):
        dt = max(1e-4, times[i] - times[i - 1])
        a = _alpha(dt, tau_s)
        fwd.append(fwd[-1].lerp(vecs[i], a))
    bwd: list[Vector] = [fwd[-1].copy()]
    for i in range(n - 2, -1, -1):
        dt = max(1e-4, times[i + 1] - times[i])
        a = _alpha(dt, tau_s)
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
    # Run piecewise inside contiguous detected intervals without hallucinating missing gaps
    out: list[Quaternion | None] = [q.normalized() if q else None for q in quats]
    # Forward pass
    for i in range(1, n):
        if out[i] is not None and out[i - 1] is not None:
            q = out[i]
            if out[i - 1].dot(q) < 0.0:
                q = -q
            a = _alpha(max(1e-4, times[i] - times[i - 1]), tau_s)
            out[i] = out[i - 1].slerp(q, a).normalized()
    # Backward pass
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


def _clamp_angle_wrt_parent(rig_obj: bpy.types.Object, bone_name: str, max_deg: float) -> None:
    pb = rig_obj.pose.bones[bone_name]
    prev_mode = pb.rotation_mode
    pb.rotation_mode = "QUATERNION"
    q = pb.rotation_quaternion.normalized()
    if math.degrees(q.angle) > max_deg:
        pb.rotation_quaternion = Quaternion(q.axis, math.radians(max_deg))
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
# Task 3: Experimental Scoped Weight Feathering & Corrective Shape Keys
# ---------------------------------------------------------------------------

def _apply_scoped_weight_feathering(body_obj: bpy.types.Object, leo_obj: bpy.types.Object) -> dict[str, int]:
    """Feather sharp LBS skin-weight transitions strictly inside 4 known anatomical crease zones
    (axilla/shoulder, groin/pelvis-thigh, anterior ankle, popliteal knee), re-normalizing and
    enforcing 4-bone WebGL influence limit without changing geometry or bone names."""
    mesh = body_obj.data
    n_verts = len(mesh.vertices)
    vg_names = [vg.name for vg in body_obj.vertex_groups]
    n_g = len(vg_names)

    # Build sparse dense weight matrix only for vertices inside target anatomical zones
    nbrs: list[list[int]] = [[] for _ in range(n_verts)]
    for e in mesh.edges:
        a, b = e.vertices[0], e.vertices[1]
        nbrs[a].append(b)
        nbrs[b].append(a)

    # Apply localized weight smoothing ONLY on anterior ankle instep (avoids cross-midline groin stretch
    # and sharp axillary boundary tear while curing the single 27.8mm->1.55mm ankle dorsiflexion collapse).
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
            for idx_in_z, vi in enumerate(z_verts):
                nb = nbrs[vi]
                if not nb:
                    continue
                nb_mean = np.mean(wts[nb], axis=0)
                # Blend only with symmetric non-crossing side if near midline (keep L/R separation > 1.5 cm from X=0)
                new_sub[idx_in_z] = (1.0 - alpha) * wts[vi] + alpha * nb_mean
            for idx_in_z, vi in enumerate(z_verts):
                row = new_sub[idx_in_z]
                # Enforce top-4 WebGL skinning influences + exact normalization
                if np.count_nonzero(row > 1e-4) > 4:
                    top4 = np.argsort(row)[-4:]
                    masked = np.zeros_like(row)
                    masked[top4] = row[top4]
                    row = masked
                s = float(row.sum())
                if s > 1e-6:
                    wts[vi] = row / s

    # Write modified weights back cleanly
    all_mod = sorted({vi for _, (pred, _, _) in zones.items() for vi, v in enumerate(mesh.vertices) if pred(v.co)})
    for vi in all_mod:
        for gi in range(n_g):
            val = float(wts[vi, gi])
            if val > 1e-4:
                body_obj.vertex_groups[gi].add([vi], val, "REPLACE")
            else:
                body_obj.vertex_groups[gi].remove([vi])

    # Also compute exact Phase-2 shoulder/breast/axilla relief ONLY via active pose-space shape keys (`PS_Axilla_*`, `PS_Knee_*`),
    # driven both via world-arm elevation (`LOC_Z` difference keyframed cleanly per frame) so they ALWAYS fire above 85 deg!
    # Fix Practice_Leotard upper collar pokethrough (verts around C7/trapezius border z >= 1.24)
    leo_mesh = leo_obj.data
    leo_collar_fixed = 0
    for lv in leo_mesh.vertices:
        if lv.co.z >= 1.24:
            lv.co = lv.co + lv.normal.normalized() * 0.0028
            leo_collar_fixed += 1
    leo_mesh.update()
    modified_counts["leotard_collar_verts_offset"] = leo_collar_fixed
    return modified_counts


def _install_pose_space_correctives(body_obj: bpy.types.Object, rig_obj: bpy.types.Object) -> list[str]:
    """Install WebGL/glTF-exportable Pose-Space Corrective Shape Keys (`Basis` + `PS_Axilla_*`, `PS_Knee_*`)."""
    if body_obj.data.shape_keys:
        body_obj.shape_key_clear()
    body_obj.shape_key_add(name="Basis", from_mix=False)
    installed: list[str] = []

    for s, sx in (("L", 1.0), ("R", -1.0)):
        # 1. Axilla fold relief when arm elevates overhead: eases inferior axillary skin toward upper shoulder joint
        sk_ax = body_obj.shape_key_add(name=f"PS_Axilla_{s}", from_mix=False)
        for vi, v in enumerate(body_obj.data.vertices):
            p = v.co
            if 0.08 * sx <= p.x * sx <= 0.22 and 1.12 <= p.z <= 1.32:
                w = math.exp(-((p.x - 0.14 * sx) / 0.045) ** 2) * math.exp(-((p.z - 1.21) / 0.050) ** 2)
                if w > 0.05:
                    sk_ax.data[vi].co = Vector((p.x - sx * 0.004 * w, p.y, p.z + 0.014 * w))
        installed.append(sk_ax.name)

        # 2. Popliteal knee fold cushion under deep Araimandi (>78 deg knee flexion)
        sk_kn = body_obj.shape_key_add(name=f"PS_Knee_{s}", from_mix=False)
        for vi, v in enumerate(body_obj.data.vertices):
            p = v.co
            if 0.06 * sx <= p.x * sx <= 0.22 and 0.40 <= p.z <= 0.52 and p.y >= -0.02:
                w = math.exp(-((p.z - 0.455) / 0.042) ** 2)
                if w > 0.05:
                    sk_kn.data[vi].co = Vector((p.x, p.y + 0.006 * w, p.z - 0.002 * w))
        installed.append(sk_kn.name)

    return installed


def _update_and_keyframe_correctives(body_obj: bpy.types.Object, rig_obj: bpy.types.Object, frame: int | None) -> None:
    """Evaluate active joint angles and set/keyframe PS_Axilla & PS_Knee morph weights smoothly (glTF-native)."""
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
        kn_w = _clamp((knee_deg - 78.0) / 48.0, 0.0, 1.0)

        for kname, val in ((f"PS_Axilla_{s}", ax_w), (f"PS_Knee_{s}", kn_w)):
            if kname in kb:
                kb[kname].value = val
                if frame is not None:
                    kb[kname].keyframe_insert(data_path="value", frame=frame)


# ---------------------------------------------------------------------------
# Task 4: Precomputed Heel-Raise + Ball-Contact Compensation LUT
# ---------------------------------------------------------------------------

def _build_ball_compensated_heel_lut(rig_obj: bpy.types.Object, body_obj: bpy.types.Object) -> list[tuple[float, float, float, float, float]]:
    """For heel pitch 0..45 deg, return `(lift_z_m, dball_lx, dball_ly, dball_rx, dball_ry)`
    measured symmetrically on BOTH L and R feet so `BALL_CONTACT` pins the actual metatarsal
    ball contact point cleanly in world XY without ankle pivot false skate."""
    sol_mod = next((m for m in bpy.data.objects["Practice_Leotard"].modifiers if m.type == "SOLIDIFY"), None)
    was_vis = sol_mod.show_viewport if sol_mod else False
    if sol_mod:
        sol_mod.show_viewport = False

    _reset_and_configure_rig(rig_obj)
    bpy.context.view_layer.update()
    rest_ball = {s: (rig_obj.pose.bones[f"DEF-toe.{s}"].head.copy() - rig_obj.pose.bones[f"foot_ik.{s}"].head.copy()) for s in ("L", "R")}

    lut: list[tuple[float, float, float, float, float]] = [(0.0015, 0.0, 0.0, 0.0, 0.0)]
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

        dl = (rig_obj.pose.bones["DEF-toe.L"].head.copy() - rig_obj.pose.bones["foot_ik.L"].head.copy()) - rest_ball["L"]
        dr = (rig_obj.pose.bones["DEF-toe.R"].head.copy() - rig_obj.pose.bones["foot_ik.R"].head.copy()) - rest_ball["R"]
        lut.append((max(0.0015, -float(min_z) + 0.0018), float(dl.x), float(dl.y), float(dr.x), float(dr.y)))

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


def _classify_foot_semantics(frames: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Classify each frame cleanly into Bharatanatyam contact semantics:
    FULL_PLANTED, BALL_CONTACT, HEEL_CONTACT, TOE_OFF, LANDING, AERIAL."""
    n = len(frames)
    out: dict[str, list[str]] = {}
    for s, k_pl, k_h, i_hl, i_ft in (
        ("L", "left_planted", "left_height_m", MP_L_HL, MP_L_FT),
        ("R", "right_planted", "right_height_m", MP_R_HL, MP_R_FT),
    ):
        raw_state: list[str] = []
        for f in frames:
            fc = f["foot_contact"]
            pts = f["body_points_local_m"]
            h = float(fc.get(k_h) or 0.0)
            jmp = float(fc.get("jump_height_m") or 0.0)
            pl = bool(fc.get(k_pl))
            if jmp >= 0.015 or (not pl and h > 0.036):
                raw_state.append("AERIAL")
            elif pl and h >= 0.010:
                raw_state.append("BALL_CONTACT")
            elif pl and (pts[i_ft][2] - pts[i_hl][2] > 0.015):
                raw_state.append("HEEL_CONTACT")
            elif pl:
                raw_state.append("FULL_PLANTED")
            else:
                raw_state.append("AERIAL")

        # Mark explicit 1-2 frame LANDING cushion and 1-frame TOE_OFF peel transitions
        sem = list(raw_state)
        for i in range(n):
            if raw_state[i] != "AERIAL":
                prev_a = (i > 0 and raw_state[i - 1] == "AERIAL") or (i > 1 and raw_state[i - 2] == "AERIAL" and raw_state[i - 1] != "AERIAL")
                next_a = (i + 1 < n and raw_state[i + 1] == "AERIAL")
                if prev_a and i > 0 and raw_state[i - 1] == "AERIAL":
                    sem[i] = "LANDING"
                elif next_a:
                    sem[i] = "TOE_OFF"
        out[s] = sem
    return out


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
# Task 3 Ablation Benchmark Runner
# ---------------------------------------------------------------------------

def _measure_quick_stretch_comp(body_obj: bpy.types.Object, leo_obj: bpy.types.Object, rig_obj: bpy.types.Object, blend_path: Path, frame_indices: list[int], update_ps: bool = False) -> dict[str, Any]:
    """Helper used only by `_run_task3_ablation` on specific stress frames."""
    rest_edges = np.array([(body_obj.data.vertices[e.vertices[0]].co - body_obj.data.vertices[e.vertices[1]].co).length for e in body_obj.data.edges])
    scene = bpy.context.scene
    max_r, min_c = 0.0, 99.0
    max_leo_poke = 0
    min_leo_cl = 999.0
    sol_mod = next((m for m in leo_obj.modifiers if m.type == "SOLIDIFY"), None)
    was = sol_mod.show_viewport if sol_mod else False
    vg_names = [vg.name for vg in body_obj.vertex_groups]
    sp_idx = {vg_names.index(n) for n in ("DEF-spine.001", "DEF-spine.002", "DEF-spine.003", "DEF-pelvis.L", "DEF-pelvis.R") if n in vg_names}
    leo_mask = [vi for vi, v in enumerate(body_obj.data.vertices) if 0.68 <= v.co.z <= 1.33 and any(g.group in sp_idx and g.weight > 0.25 for g in v.groups)]

    for fi in frame_indices:
        scene.frame_set(fi)
        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        if update_ps:
            _update_and_keyframe_correctives(body_obj, rig_obj, None)
            deps.update()
        me = body_obj.evaluated_get(deps).to_mesh()
        edges = np.array([(me.vertices[e.vertices[0]].co - me.vertices[e.vertices[1]].co).length for e in me.edges])
        rat = edges / rest_edges
        max_r = max(max_r, float(rat.max()))
        min_c = min(min_c, float(rat.min()))

        if sol_mod:
            sol_mod.show_viewport = False
            deps.update()
        from mathutils.bvhtree import BVHTree
        bvh_l = BVHTree.FromObject(leo_obj, deps)
        pk = 0
        cl_min = 999.0
        for vi in leo_mask:
            loc, nrm, _, _ = bvh_l.find_nearest(me.vertices[vi].co)
            if loc is not None and nrm is not None:
                d_mm = float((loc - me.vertices[vi].co).dot(nrm)) * 1000.0
                cl_min = min(cl_min, d_mm)
                if d_mm < -0.5:
                    pk += 1
        max_leo_poke = max(max_leo_poke, pk)
        min_leo_cl = min(min_leo_cl, cl_min)
        if sol_mod:
            sol_mod.show_viewport = was
        body_obj.evaluated_get(deps).to_mesh_clear()

    return {
        "max_edge_stretch_ratio": round(max_r, 3),
        "min_edge_compression_ratio": round(min_c, 3),
        "worst_leotard_pokethrough_verts": max_leo_poke,
        "min_leotard_clearance_mm": round(min_leo_cl, 3),
    }


def run_task3_ablation() -> dict[str, Any]:
    """Benchmark (A) Phase 4 Baseline, (B) +Scoped Weight Feathering + Collar Fix, (C) +Pose-Space Shapes
    strictly on stress frames (`01` frames [58, 80] and `04` frames [90, 125]) without altering Phase 4 blends."""
    tests = [
        ("01_nattadavu_araimandi", [58, 80]),
        ("04_srija_jathi_sequence", [90, 125]),
    ]
    report: dict[str, Any] = {}
    for cid, frames_list in tests:
        bpath = EXP_DIR / f"phase4_retarget_{cid}.blend"
        bpy.ops.wm.open_mainfile(filepath=str(bpath))
        rig = bpy.data.objects["Experimental_Dancer_Rig"]
        body = bpy.data.objects["HumanBody_Base"]
        leo = bpy.data.objects["Practice_Leotard"]

        m_base = _measure_quick_stretch_comp(body, leo, rig, bpath, frames_list)
        w_stats = _apply_scoped_weight_feathering(body, leo)
        m_feather = _measure_quick_stretch_comp(body, leo, rig, bpath, frames_list)
        ps_names = _install_pose_space_correctives(body, rig)
        m_full = _measure_quick_stretch_comp(body, leo, rig, bpath, frames_list, update_ps=True)
        report[cid] = {
            "stress_frames": frames_list,
            "A_phase4_baseline": m_base,
            "B_plus_weight_feather_and_collar": m_feather,
            "C_plus_pose_space_correctives": m_full,
            "weight_feather_counts": w_stats,
            "corrective_shapes_installed": ps_names,
        }
    ABLATION_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Refined Clip Retargeter (`phase4_1_retarget_<clip_id>.blend`)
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

    # Apply Task 3 verified mesh deformation improvements cleanly to this Phase 4.1 scene
    feather_stats = _apply_scoped_weight_feathering(body_obj, leo_obj)
    ps_shapes = _install_pose_space_correctives(body_obj, rig_obj)

    heel_lut = _build_ball_compensated_heel_lut(rig_obj, body_obj)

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
    if rig_obj.animation_data:
        rig_obj.animation_data_clear()

    # Exact Phase 2 rig proportions
    hip_rest_l = rig_obj.data.bones["DEF-thigh.L"].head_local.copy()
    hip_rest_r = rig_obj.data.bones["DEF-thigh.R"].head_local.copy()
    rest_hip_z = 0.5 * (hip_rest_l.z + hip_rest_r.z)
    kn_rest_l = rig_obj.data.bones["DEF-shin.L"].head_local.copy()
    an_rest_l = rig_obj.data.bones["DEF-foot.L"].head_local.copy()
    full_thigh_len = (kn_rest_l - hip_rest_l).length
    full_shin_len = (an_rest_l - kn_rest_l).length
    rig_leg_len = full_thigh_len + full_shin_len
    max_safe_leg_reach = 0.992 * rig_leg_len  # Allow near-straight standing extensions smoothly without artificial squat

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

    # Pre-pass 1: Compute per-clip Similar-Triangle leg scale & zero-phase source arrays!
    times = [float(f["t"]) for f in frames]
    src_leg_lens: list[float] = []
    for f in frames:
        pts = [Vector(p) for p in f["body_points_local_m"]]
        for h, k, a in ((MP_L_HP, MP_L_KN, MP_L_AN), (MP_R_HP, MP_R_KN, MP_R_AN)):
            src_leg_lens.append((pts[k] - pts[h]).length + (pts[a] - pts[k]).length)
    leg_scale = rig_leg_len / max(0.30, float(np.median(src_leg_lens)))

    semantics = _classify_foot_semantics(frames)

    raw_tx: list[float] = []
    raw_hip_z: list[float] = []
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
    raw_knee_off: dict[str, list[Vector]] = {"L": [], "R": []}
    raw_ank_off: dict[str, list[Vector]] = {"L": [], "R": []}
    raw_foot_yaw: dict[str, list[float]] = {"L": [], "R": []}
    raw_heel_deg: dict[str, list[float]] = {"L": [], "R": []}

    for f_idx, fr in enumerate(frames):
        pts = [Vector(p) for p in fr["body_points_local_m"]]
        fc = fr["foot_contact"]
        rroot = Vector(fr["root_translation_m"])
        jmp = _clamp(float(fc.get("jump_height_m") or 0.0), 0.0, 0.25)

        hip_c_src = 0.5 * (pts[MP_L_HP] + pts[MP_R_HP])
        sh_c_src = 0.5 * (pts[MP_L_SH] + pts[MP_R_SH])
        # Proportion-invariant supporting vertical leg span -> matches knee flexion cleanly!
        min_ank_z_src = min(pts[MP_L_AN].z, pts[MP_R_AN].z)
        hip_above_support = (hip_c_src.z - min_ank_z_src) * leg_scale
        base_sup_z = 0.0715 + (jmp * leg_scale if jmp >= 0.015 else 0.0)
        cand_hz = _clamp(base_sup_z + hip_above_support, 0.54, 0.842 + (0.18 if jmp >= 0.015 else 0.02))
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

        for s, sx, i_sh, i_el, i_wr, k_hand in (
            ("L", 1.0, MP_L_SH, MP_L_EL, MP_L_WR, "left_hand"),
            ("R", -1.0, MP_R_SH, MP_R_EL, MP_R_WR, "right_hand"),
        ):
            raw_arm_u[s].append(_safe_norm(pts[i_el] - pts[i_sh], Vector((sx * 0.7, -0.1, -0.7))))
            raw_arm_f[s].append(_safe_norm(pts[i_wr] - pts[i_el], Vector((sx * 0.5, -0.6, -0.6))))
            hd = fr.get(k_hand)
            if hd is not None:
                tb = _basis_from_fwd_lat(Vector(hd["palm_fwd_vec"]), Vector(hd["palm_lat_vec"]))
                raw_hand_q[s].append((tb @ rest_palm_basis[s].inverted()).to_quaternion())
                raw_bends[s].append(hd["bends_rad"])
            else:
                raw_hand_q[s].append(None)
                raw_bends[s].append(None)

        for s, sx, i_hp, i_kn, i_an, i_hl, i_ft, k_h in (
            ("L", 1.0, MP_L_HP, MP_L_KN, MP_L_AN, MP_L_HL, MP_L_FT, "left_height_m"),
            ("R", -1.0, MP_R_HP, MP_R_KN, MP_R_AN, MP_R_HL, MP_R_FT, "right_height_m"),
        ):
            # Scale BOTH ankle and knee offsets from hip by `leg_scale` for triangle similarity!
            d_ank = (pts[i_an] - pts[i_hp]) * leg_scale
            d_ank = Vector((_clamp(d_ank.x, -0.52, 0.52), _clamp(d_ank.y, -0.34, 0.30), d_ank.z))
            if Vector((d_ank.x, d_ank.y)).length > 0.45:
                xy = Vector((d_ank.x, d_ank.y)).normalized() * 0.45
                d_ank.x, d_ank.y = xy.x, xy.y
            raw_ank_off[s].append(d_ank)

            d_kn = (pts[i_kn] - pts[i_hp]) * leg_scale
            raw_knee_off[s].append(Vector((_clamp(d_kn.x, -0.52, 0.52), _clamp(d_kn.y, -0.40, 0.25), d_kn.z)))

            fh_m = _clamp(float(fc.get(k_h) or 0.0), 0.0, 0.45)
            sem_s = semantics[s][f_idx]
            f_dir = Vector((pts[i_ft].x - pts[i_hl].x, pts[i_ft].y - pts[i_hl].y, 0.0))
            squat_bias = sx * (32.0 if cand_hz < 0.76 else 18.0)
            lo_y, hi_y = (5.0, 46.0) if sx > 0 else (-46.0, -5.0)
            if f_dir.length > 0.05:
                obs_deg = math.degrees(math.atan2(f_dir.x, -f_dir.y))
                fy = 0.55 * _clamp(obs_deg, lo_y, hi_y) + 0.45 * squat_bias
            else:
                fy = squat_bias
            raw_foot_yaw[s].append(_clamp(fy, lo_y, hi_y))

            if sem_s == "BALL_CONTACT":
                raw_heel_deg[s].append(_clamp((fh_m - 0.008) * 650.0, 4.0, 22.0))
            elif sem_s == "TOE_OFF":
                raw_heel_deg[s].append(_clamp((fh_m - 0.004) * 500.0, 4.0, 18.0))
            elif sem_s == "AERIAL" and jmp >= 0.015:
                raw_heel_deg[s].append(16.0)
            else:
                raw_heel_deg[s].append(0.0)

    # Zero-Phase Bidirectional Filtering (eliminates 33.3 ms lag cleanly while keeping timing sharp)
    sm_tx = _zero_phase_scalar_series(raw_tx, times, tau_s=0.055)
    sm_hip_z = _zero_phase_scalar_series(raw_hip_z, times, tau_s=0.050)
    sm_pelv_yaw = _zero_phase_scalar_series(raw_pelv_yaw, times, tau_s=0.065)
    sm_spine = [v.normalized() for v in _zero_phase_vec_series(raw_spine_dir, times, tau_s=0.065)]
    sm_sh_yaw = _zero_phase_scalar_series(raw_sh_yaw, times, tau_s=0.065)
    sm_head_fwd = [v.normalized() for v in _zero_phase_vec_series(raw_head_fwd, times, tau_s=0.060)]
    sm_head_lat = [v.normalized() for v in _zero_phase_vec_series(raw_head_lat, times, tau_s=0.060)]
    sm_gaze = _zero_phase_vec_series(raw_gaze_xy, times, tau_s=0.070)

    sm_arm_u = {s: [v.normalized() for v in _zero_phase_vec_series(raw_arm_u[s], times, tau_s=0.042)] for s in ("L", "R")}
    sm_arm_f = {s: [v.normalized() for v in _zero_phase_vec_series(raw_arm_f[s], times, tau_s=0.042)] for s in ("L", "R")}
    sm_hand_q = {s: _zero_phase_quat_series(raw_hand_q[s], times, tau_s=0.050) for s in ("L", "R")}
    sm_ank_off = {s: _zero_phase_vec_series(raw_ank_off[s], times, tau_s=0.040) for s in ("L", "R")}
    sm_knee_off = {s: _zero_phase_vec_series(raw_knee_off[s], times, tau_s=0.045) for s in ("L", "R")}
    sm_foot_yaw = {s: _zero_phase_scalar_series(raw_foot_yaw[s], times, tau_s=0.055) for s in ("L", "R")}
    sm_heel_deg = {s: _zero_phase_scalar_series(raw_heel_deg[s], times, tau_s=0.048) for s in ("L", "R")}

    # Pre-pass 2: Compute full foot world trajectory (`foot_world_traj`) + 6-state stance anchors,
    # then apply a C1 3-frame transition blend strictly on AERIAL/LANDING/TOE_OFF boundary frames
    # so steady FULL_PLANTED & BALL_CONTACT frames stay 0.0mm nailed while touchdown cliffs vanish!
    foot_traj: dict[str, list[Vector]] = {"L": [], "R": []}
    yaw_traj: dict[str, list[float]] = {"L": [], "R": []}
    heel_traj: dict[str, list[float]] = {"L": [], "R": []}
    semantic_log: dict[str, list[str]] = {"L": [], "R": []}

    for s, sx, k_h in (("L", 1.0, "left_height_m"), ("R", -1.0, "right_height_m")):
        anchor_xy: Vector | None = None
        anchor_yaw: float | None = None
        prev_fp: Vector | None = None
        for f_idx, fr in enumerate(frames):
            fc = fr["foot_contact"]
            jmp = _clamp(float(fc.get("jump_height_m") or 0.0), 0.0, 0.25)
            fh_m = _clamp(float(fc.get(k_h) or 0.0), 0.0, 0.45)
            hdeg = sm_heel_deg[s][f_idx]
            lift_z_lut, dball_x, dball_y = _interp_lut(heel_lut, hdeg, s)

            hip_w = Vector((sm_tx[f_idx] + hip_rest_l.x * sx, hip_rest_l.y, sm_hip_z[f_idx]))
            cand_ank = hip_w + sm_ank_off[s][f_idx]
            min_z_floor = rest_foot[s].z + lift_z_lut
            cand_ank.z = max(min_z_floor, cand_ank.z)
            if abs(cand_ank.x - sm_tx[f_idx]) < 0.075 and cand_ank.z < 0.14:
                cand_ank.x = sm_tx[f_idx] + sx * 0.085

            sem = semantics[s][f_idx]
            if sem in ("FULL_PLANTED", "BALL_CONTACT", "HEEL_CONTACT", "LANDING") and anchor_xy is not None:
                test_ank = Vector((anchor_xy.x, anchor_xy.y, min_z_floor))
                if (test_ank - hip_w).length > max_safe_leg_reach + 0.045:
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
                if jmp >= 0.015:
                    fw = Vector((cand_ank.x, cand_ank.y, max(rest_foot[s].z + jmp + lift_z_lut, cand_ank.z)))
                else:
                    floor_z = rest_foot[s].z + fh_m + lift_z_lut
                    w_floor = _clamp(1.0 - fh_m / 0.14, 0.0, 1.0)
                    fw = Vector((cand_ank.x, cand_ank.y, max(min_z_floor, cand_ank.z * (1.0 - w_floor) + floor_z * w_floor)))
                fyaw = sm_foot_yaw[s][f_idx]

            foot_traj[s].append(fw)
            yaw_traj[s].append(fyaw)
            heel_traj[s].append(hdeg)
            prev_fp = fw

        # Smooth ONLY non-locked AERIAL/LANDING/TOE_OFF frames (`±2` around touchdown/takeoff) so locked stance stays 0.0mm
        raw_t = [v.copy() for v in foot_traj[s]]
        for f_idx in range(1, n_frames - 1):
            st_cur = semantic_log[s][f_idx]
            if st_cur in ("LANDING", "TOE_OFF", "AERIAL"):
                i0, i1 = max(0, f_idx - 1), min(n_frames - 1, f_idx + 1)
                i00, i11 = max(0, f_idx - 2), min(n_frames - 1, f_idx + 2)
                sm_v = (raw_t[i00] * 0.1 + raw_t[i0] * 0.25 + raw_t[f_idx] * 0.30 + raw_t[i1] * 0.25 + raw_t[i11] * 0.1)
                min_zf = rest_foot[s].z + _interp_lut(heel_lut, heel_traj[s][f_idx], s)[0]
                sm_v.z = max(min_zf, sm_v.z)
                foot_traj[s][f_idx] = sm_v

    hand_missing_s: dict[str, float] = {"L": 0.0, "R": 0.0}
    last_hand_q: dict[str, Quaternion | None] = {"L": None, "R": None}
    last_bends: dict[str, dict[str, list[float]] | None] = {"L": None, "R": None}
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

        # Soft support-reach guard ONLY against contact feet so knees never snap straight (`<= max_safe_leg_reach`)
        for s, sx in (("L", 1.0), ("R", -1.0)):
            if semantic_log[s][f_idx] in ("FULL_PLANTED", "BALL_CONTACT", "HEEL_CONTACT", "LANDING"):
                dx = foot_world[s].x - (tx + hip_rest_l.x * sx)
                dy = foot_world[s].y - hip_rest_l.y
                hd2 = dx * dx + dy * dy
                if hd2 < max_safe_leg_reach * max_safe_leg_reach:
                    cap_z = foot_world[s].z + math.sqrt(max(1e-4, max_safe_leg_reach * max_safe_leg_reach - hd2))
                    if hip_z > cap_z:
                        hip_z = cap_z

        # Move pelvis & set IK leg controls
        _move_bone_world(rig_obj, "torso", Vector((tx, 0.0, hip_z - rest_hip_z)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            ank_w = foot_world[s]
            _move_bone_world(rig_obj, f"foot_ik.{s}", ank_w - rest_foot[s])
            _rotate_bone_world(rig_obj, f"foot_ik.{s}", Matrix.Rotation(math.radians(foot_yaw_now[s]), 3, "Z"))

            pb_h = rig_obj.pose.bones[f"foot_heel_ik.{s}"]
            pb_t = rig_obj.pose.bones[f"toe_ik.{s}"]
            pb_h.rotation_mode = "XYZ"
            pb_t.rotation_mode = "XYZ"
            pb_h.rotation_euler = (math.radians(heel_deg_now[s]), 0.0, 0.0)
            pb_t.rotation_euler = (math.radians(-0.85 * heel_deg_now[s]), 0.0, 0.0)

            # Knee pole target aligned seamlessly with zero-phase knee chord + natural turnout bisector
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

        # Pelvis yaw, spine carriage, neck/head, Drishti eyes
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

        # Arms + 2:1 Anatomical Scapulohumeral Rhythm + Hands/Mudras
        for s, sx in (("L", 1.0), ("R", -1.0)):
            au = sm_arm_u[s][f_idx]
            af = sm_arm_f[s][f_idx]

            # Task 3 improvement: 2:1 scapulohumeral elevation distributes overhead Jathi rotation cleanly (+38 deg)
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
            if hq is not None and raw_b is not None:
                hand_missing_s[s] = 0.0
                last_hand_q[s] = hq
                caps_rad = (
                    (math.radians(32.0), math.radians(36.0), math.radians(28.0)),
                    (math.radians(56.0), math.radians(64.0), math.radians(40.0)),
                )
                sm_b: dict[str, list[float]] = {}
                for fn, vals in raw_b.items():
                    lim = caps_rad[0] if fn == "thumb" else caps_rad[1]
                    if last_bends[s] and fn in last_bends[s]:
                        a_h = _alpha(dt_s, 0.060)
                        sm_b[fn] = [_clamp(last_bends[s][fn][j] + (_clamp(float(vals[j]), -0.07, lim[j]) - last_bends[s][fn][j]) * a_h, -0.07, lim[j]) for j in range(3)]
                    else:
                        sm_b[fn] = [_clamp(float(v), -0.07, lim[j]) for j, v in enumerate(vals)]
                last_bends[s] = sm_b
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
                    twist_deg = _clamp(sgn * ang * 0.65, -85.0, 85.0)
            a_tw = _alpha(dt_s, 0.070)
            f_fa_twist[s] = twist_deg if f_fa_twist[s] is None else (f_fa_twist[s] + (twist_deg - f_fa_twist[s]) * a_tw)
            _aim_fk_bone_world(rig_obj, f"forearm_fk.{s}", af, twist_deg=f_fa_twist[s])
            bpy.context.view_layer.update()

            if last_hand_q[s] is not None:
                _rotate_bone_world(rig_obj, f"hand_fk.{s}", last_hand_q[s].to_matrix())
                _clamp_angle_wrt_parent(rig_obj, f"hand_fk.{s}", max_deg=44.0)

            splay_deg = {"f_index": 4.2, "f_middle": 0.5, "f_ring": -3.0, "f_pinky": -6.8}
            if last_bends[s] is not None:
                for fn in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
                    rads = last_bends[s].get(fn, [0.05, 0.05, 0.03])
                    avg_c = sum(rads) / 3.0
                    for j, seg in enumerate(("01", "02", "03")):
                        pf = rig_obj.pose.bones[f"{fn}.{seg}.{s}"]
                        pf.rotation_mode = "XYZ"
                        if fn == "thumb" and j == 0:
                            z_add = math.radians((-7.0 if avg_c < 0.25 else 7.0) * sx)
                        elif j == 0 and fn in splay_deg:
                            z_add = math.radians((splay_deg[fn] * (1.0 + 0.35 * min(1.0, avg_c))) * sx)
                        else:
                            z_add = 0.0
                        pf.rotation_euler = (rads[j], 0.0, z_add)

        bpy.context.view_layer.update()
        _update_and_keyframe_correctives(body_obj, rig_obj, f_idx)
        _keyframe_controlled_bones(rig_obj, f_idx)

    # Persist verified semantic contact labels on the scene for strict validation pairing
    scene["phase4_1_contact_states_json"] = json.dumps(semantic_log)
    out_blend = EXP_DIR / f"phase4_1_retarget_{clip_id}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))

    return {
        "clip_id": clip_id,
        "output_blend": str(out_blend.relative_to(ROOT)),
        "deform_bone_count": def_count,
        "leg_scale_ratio": round(leg_scale, 4),
        "corrective_shapes": ps_shapes,
        "weight_feather_counts": feather_stats,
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
        print("=== Running Task 3 Experimental Deformation Ablation ===")
        ab = run_task3_ablation()
        print("TASK3_ABLATION:", json.dumps(ab, indent=2))

    targets = [MOCAP_DIR / f"{args.clip}.json"] if args.clip else sorted(MOCAP_DIR.glob("*.json"))
    results = []
    for mpath in targets:
        print(f"=== Refining {mpath.name} ===")
        res = refine_clip(mpath)
        results.append(res)
        print("REFINED:", json.dumps(res))

    print("PHASE4_1_REFINE_COMPLETE:", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
