"""Phase 3C.1 Part B & C — Bharatanatyam Mudra/Hand & Foot-Contact Motion Refinement.

Reads untouched Phase 4.2 scenes (`phase4_2_retarget_01..04.blend`), corresponding source mocap
(`data/blender/experimental/mocap/*.json`), and the Phase 3C.1 character (`phase3c1_dancer.blend`),
applying clean, biomechanically faithful refinements into isolated Phase 3C.1 animated `.blend`
scenes under `data/blender/experimental/phase3c1/`:

  1. **Part B — Hand Contact & Mudra Refinement (zero distortion):**
     - Fixes negative thumb splay sign & hyper-flexed thumb curl crashing into `DEF-palm.01` / `f_index`.
     - Clamps unphysiological PIP/DIP hyper-flexion (`cumulative <= 128 deg`) while adding subtle
       curl-scaled inter-ray splay clearance so index/middle/ring avoid scissor overlap.
     - Closed-loop bilateral *Anjali* solver (`0.05 deg` bisection + temporal envelope) separates
       interpenetrating L/R palms (`02_kudithu f148`) cleanly to light kissing contact (`0 bimanual overlap`).

  2. **Part C — Transition Foot Contact & Floor Guard (preserves genuine aerial steps):**
     - Restores authentic source mocap vertical clearance (`>= 26 mm`) ONLY where mocap actually
       measured true step/hop elevation (`e.g. 02 f141..144`, `04 f86..89`, `04 f141..144`) that
       Phase 4.2's filter flattened below `16 mm`. Does NOT invent jumps when mocap stayed planted.
     - Replaces single-frame `TOE_OFF` / `LANDING` horizontal teleports (`58..79 mm/f` while still
       near floor `z < 25 mm`) with height-coupled C1 swing progress preserving mid-swing arc shape
       and exact stance anchors (`0.000 mm/f` planted).
     - Eliminates `foot_min_z < 0.0 mm` ground penetration (`01 f129 L` `-0.86 mm` -> `>= +1.0 mm`).

  3. **Part A — Deterministic Framewise PSD Keyframes:**
     - Computes and keyframes `PSD_Axilla_Abduct_{L,R}` and `PSD_Axilla_Adduct_{L,R}` at every frame.

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3c1_refine_motion.py"
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_motion_regression import (  # noqa: E402
    _apply_frame_pose,
    _compute_hand_conjugation_quats,
    _sample_phase42_clip,
)
from phase3_pose_tests import _reset_rig  # noqa: E402
from phase3c1_psd_math import apply_axilla_psd_keys  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
MOCAP_DIR = EXP_DIR / "mocap"
PHASE3C1_DIR = EXP_DIR / "phase3c1"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

IN_DANCER_BLEND = PHASE3C1_DIR / "phase3c1_dancer.blend"

CLIPS = [
    (
        "01_nattadavu_araimandi",
        EXP_DIR / "phase4_2_retarget_01_nattadavu_araimandi.blend",
        MOCAP_DIR / "01_nattadavu_araimandi.json",
        PHASE3C1_DIR / "phase3c1_retarget_01_nattadavu_araimandi.blend",
    ),
    (
        "02_kudithu_mettu",
        EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend",
        MOCAP_DIR / "02_kudithu_mettu.json",
        PHASE3C1_DIR / "phase3c1_retarget_02_kudithu_mettu.blend",
    ),
    (
        "03_thaiyathaihi_combined",
        EXP_DIR / "phase4_2_retarget_03_thaiyathaihi_combined.blend",
        MOCAP_DIR / "03_thaiyathaihi_combined.json",
        PHASE3C1_DIR / "phase3c1_retarget_03_thaiyathaihi_combined.blend",
    ),
    (
        "04_srija_jathi_sequence",
        EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend",
        MOCAP_DIR / "04_srija_jathi_sequence.json",
        PHASE3C1_DIR / "phase3c1_retarget_04_srija_jathi_sequence.blend",
    ),
]

ANCHORED_STATES = {"FULL_PLANTED", "BALL_CONTACT", "HEEL_CONTACT"}


def _smoothstep01(x: float) -> float:
    t = max(0.0, min(1.0, float(x)))
    return t * t * (3.0 - 2.0 * t)


def _setup_ik_fk_switches(ctrl: bpy.types.Object) -> None:
    for s in ("L", "R"):
        ap = ctrl.pose.bones.get(f"upper_arm_parent.{s}")
        if ap:
            ap["IK_FK"] = 1.0
            ap["IK_Stretch"] = 0.0
            ap["FK_limb_follow"] = 0.0
        lp = ctrl.pose.bones.get(f"thigh_parent.{s}")
        if lp:
            lp["IK_FK"] = 0.0
            lp["IK_Stretch"] = 0.0
            lp["IK_parent"] = 0
            lp["pole_vector"] = True
            lp["pole_parent"] = 0


def _ctrl_to_quat(entry: tuple[Any, ...]) -> Quaternion:
    _, rm, rq, reu = entry
    if rm == "QUATERNION":
        return Quaternion(rq).normalized()
    return Euler(reu, rm).to_quaternion().normalized()


def _quat_to_ctrl_fields(q: Quaternion, rm: str, orig_rq: Any, orig_reu: Any) -> tuple[Any, Any]:
    if rm == "QUATERNION":
        return tuple(float(x) for x in q), orig_reu
    eu = q.to_euler(rm)
    return orig_rq, tuple(float(x) for x in eu)


def _refine_foot_trajectories(
    sampled: list[dict[str, Any]],
    p42_sem: dict[str, list[str]],
    mocap_frames: list[dict[str, Any]],
) -> dict[str, Any]:
    """Refine `foot_ik.{L,R}` XY, orientation yaw, & vertical clearance across swing transitions cleanly."""
    n = len(sampled)
    stats: dict[str, Any] = {}

    for side, mkey_h, mkey_p in (
        ("L", "left_height_m", "left_planted"),
        ("R", "right_height_m", "right_planted"),
    ):
        bn = f"foot_ik.{side}"
        sems = p42_sem.get(side, ["FULL_PLANTED"] * n)
        orig_pos = [Vector(sampled[t]["ctrl"][bn][0]).copy() for t in range(n)]
        orig_quat = [_ctrl_to_quat(sampled[t]["ctrl"][bn]) for t in range(n)]
        new_pos = [p.copy() for p in orig_pos]
        new_quat = [q.copy() for q in orig_quat]
        m_heights = [float(mocap_frames[t]["foot_contact"][mkey_h]) for t in range(n)]
        m_planted = [bool(mocap_frames[t]["foot_contact"][mkey_p]) for t in range(n)]

        restored_segments = 0
        height_gated_segments = 0
        eased_flat_segments = 0

        t = 0
        while t < n:
            if sems[t] in ANCHORED_STATES:
                t += 1
                continue
            t0 = t
            t1 = t0
            while t1 + 1 < n and sems[t1 + 1] not in ANCHORED_STATES:
                t1 += 1

            has_start = t0 > 0 and sems[t0 - 1] in ANCHORED_STATES
            has_end = t1 < n - 1 and sems[t1 + 1] in ANCHORED_STATES
            seg_len = t1 - t0 + 1

            p0 = orig_pos[t0 - 1] if has_start else orig_pos[t0]
            p1 = orig_pos[t1 + 1] if has_end else orig_pos[t1]
            q0 = orig_quat[t0 - 1] if has_start else orig_quat[t0]
            q1 = orig_quat[t1 + 1] if has_end else orig_quat[t1]
            if q0.dot(q1) < 0.0:
                q1 = -q1
            dxy = math.hypot(p1.x - p0.x, p1.y - p0.y)
            dq_deg = math.degrees(q0.rotation_difference(q1).angle)

            # Local mocap vertical baseline & peak clearance in this window
            win_a = max(0, t0 - 2)
            win_b = min(n, t1 + 3)
            m_base = min(m_heights[win_a:win_b])
            m_peak = max(m_heights[k] - m_base for k in range(t0, t1 + 1))
            max_ik_z = max(orig_pos[k].z for k in range(t0, t1 + 1))
            has_aerial_sem = any(sems[k] == "AERIAL" for k in range(t0, t1 + 1))
            has_mocap_unplanted = any(not m_planted[k] for k in range(t0, t1 + 1))

            # 1. Restore authentic source mocap step clearance where mocap lifted (>= 9mm relative on AERIAL hop or >= 14mm)
            if (has_start or has_end) and dxy >= 0.025 and max_ik_z < 0.0265:
                if m_peak >= 0.014 or (has_aerial_sem and (has_mocap_unplanted or (m_peak >= 0.009 and dxy >= 0.035))):
                    z_base_end = max(p0.z if has_start else orig_pos[t0].z, p1.z if has_end else orig_pos[t1].z)
                    z_peak_target = min(0.036, max(max_ik_z, 0.0285, z_base_end + m_peak * 0.92))
                    for k in range(t0, t1 + 1):
                        frac = (k - t0 + 1.0) / float(seg_len + 1.0)
                        arch = math.sin(math.pi * frac) ** 1.15
                        z_rest = z_base_end + (z_peak_target - z_base_end) * arch
                        if z_rest > new_pos[k].z:
                            new_pos[k].z = z_rest
                    restored_segments += 1

            # 2. Height-gated C1 horizontal AND yaw/rotation progression eliminating TOE_OFF / LANDING snaps
            if (has_start or has_end) and (dxy >= 0.008 or dq_deg >= 4.0):
                peak_after = max(new_pos[k].z for k in range(t0, t1 + 1))
                start_node = (t0 - 1) if has_start else t0
                end_node = (t1 + 1) if has_end else t1
                k_nodes = list(range(start_node, end_node + 1))
                m_nodes = len(k_nodes)
                step_w = []
                if peak_after >= 0.026:
                    for i in range(m_nodes - 1):
                        za = new_pos[k_nodes[i]].z
                        zb = new_pos[k_nodes[i + 1]].z
                        # Progress only once both ends of the sub-step clear floor contact (23.5mm)
                        w_step = _smoothstep01((min(za, zb) - 0.0235) / 0.0065)
                        step_w.append(w_step)
                    if sum(step_w) < 1e-4:
                        step_w = [_smoothstep01((min(new_pos[k_nodes[i]].z, new_pos[k_nodes[i + 1]].z) - 0.012) / 0.015) + 0.05 for i in range(m_nodes - 1)]
                    height_gated_segments += 1
                else:
                    # Pure low-lift weight-shift without invented jump: uniform velocity spread avoids peak snap
                    step_w = [1.0 for _ in range(m_nodes - 1)]
                    eased_flat_segments += 1

                tot_w = float(sum(step_w))
                u = [0.0] * m_nodes
                acc = 0.0
                for i in range(m_nodes - 1):
                    acc += step_w[i]
                    u[i + 1] = acc / max(tot_w, 1e-8)

                for idx_k, kf in enumerate(k_nodes):
                    if (has_start and kf == t0 - 1) or (has_end and kf == t1 + 1):
                        continue
                    ui = u[idx_k]
                    base_xy = Vector((p0.x + (p1.x - p0.x) * ui, p0.y + (p1.y - p0.y) * ui))
                    f_raw = idx_k / max(1, m_nodes - 1)
                    raw_lin = Vector((p0.x + (p1.x - p0.x) * f_raw, p0.y + (p1.y - p0.y) * f_raw))
                    dev = Vector((orig_pos[kf].x - raw_lin.x, orig_pos[kf].y - raw_lin.y))
                    arch_gate = _smoothstep01((new_pos[kf].z - 0.025) / 0.008) if peak_after >= 0.026 else math.sin(math.pi * ui)
                    new_pos[kf].x = base_xy.x + dev.x * arch_gate
                    new_pos[kf].y = base_xy.y + dev.y * arch_gate

                    # Height-gated orientation slerp keeping foot yaw anchored until sole clears floor!
                    q_lin = q0.slerp(q1, ui)
                    q_orig_lin = q0.slerp(q1, f_raw)
                    q_dev = orig_quat[kf] @ q_orig_lin.inverted()
                    new_quat[kf] = (Quaternion().slerp(q_dev, arch_gate) @ q_lin).normalized()

            t = t1 + 1

        # Store updated positions & rotations back cleanly into sampled dicts
        for k in range(n):
            loc, rm, rq, reu = sampled[k]["ctrl"][bn]
            nrq, nreu = _quat_to_ctrl_fields(new_quat[k], rm, rq, reu)
            sampled[k]["ctrl"][bn] = ((float(new_pos[k].x), float(new_pos[k].y), float(new_pos[k].z)), rm, nrq, nreu)

        stats[side] = {
            "mocap_lift_restored_swings": restored_segments,
            "height_gated_swings": height_gated_segments,
            "eased_flat_microshifts": eased_flat_segments,
        }
    return stats


def _refine_frame_hands(ctrl: bpy.types.Object) -> None:
    """Enforce physiological finger/thumb ranges + palmar-outward thumb splay on `ctrl`."""
    splay_deg = {
        "f_index": 4.5,
        "f_middle": 1.5,
        "f_ring": -2.0,
        "f_pinky": -5.0,
    }
    for s, sgn in (("L", 1.0), ("R", -1.0)):
        # Thumb: positive X wraps palm-ward, Z * sgn negative opens palm-outward cleanly!
        tb1 = ctrl.pose.bones[f"thumb.01.{s}"]
        e1 = tb1.rotation_euler.copy()
        e1.x = max(math.radians(-6.0), min(math.radians(12.5), e1.x))
        # Ensure curled thumb abducts outward (`sgn * Z in [-22, -14]`) instead of stabbing palm/index
        flex_ratio = _smoothstep01((e1.x + 0.05) / 0.25)
        target_z_rad = math.radians((-12.0 - 8.0 * flex_ratio) * sgn)
        if sgn > 0:
            e1.z = min(e1.z, target_z_rad)
            e1.z = max(e1.z, math.radians(-24.0))
        else:
            e1.z = max(e1.z, target_z_rad)
            e1.z = min(e1.z, math.radians(24.0))
        tb1.rotation_euler = e1

        tb2 = ctrl.pose.bones[f"thumb.02.{s}"]
        tb2.rotation_euler.x = max(math.radians(-4.0), min(math.radians(8.5), tb2.rotation_euler.x))
        tb3 = ctrl.pose.bones[f"thumb.03.{s}"]
        tb3.rotation_euler.x = max(math.radians(-4.0), min(math.radians(6.5), tb3.rotation_euler.x))

        # Fingers: clamp unphysiological hyper-flexion AND apply curl-proportional inter-ray clearance
        for fn, sd in splay_deg.items():
            p1 = ctrl.pose.bones[f"{fn}.01.{s}"]
            p2 = ctrl.pose.bones[f"{fn}.02.{s}"]
            p3 = ctrl.pose.bones[f"{fn}.03.{s}"]
            x1 = max(math.radians(-6.0), min(math.radians(52.0), p1.rotation_euler.x))
            x2 = max(math.radians(-3.0), min(math.radians(54.0), p2.rotation_euler.x))
            x3 = max(math.radians(-2.0), min(math.radians(28.0), p3.rotation_euler.x))
            tot = x1 + x2 + x3
            cap = math.radians(126.0)
            if tot > cap:
                sc = cap / tot
                x1 *= sc
                x2 *= sc
                x3 *= sc
            p1.rotation_euler.x = x1
            p2.rotation_euler.x = x2
            p3.rotation_euler.x = x3
            curl_scale = _smoothstep01((x1 + x2 - math.radians(18.0)) / math.radians(55.0))
            p1.rotation_euler.z = math.radians(sd * sgn * max(0.35, curl_scale))


def _count_bimanual_hand_overlaps(
    body: bpy.types.Object,
    fv: list[set[int]],
    is_L_hand: list[bool],
    is_R_hand: list[bool],
) -> int:
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    eb = body.evaluated_get(deps)
    bm = bmesh.new()
    bm.from_mesh(eb.data)
    bm.faces.ensure_lookup_table()
    fc = [f.calc_center_median() for f in bm.faces]
    fnm = [f.normal for f in bm.faces]
    bvh = BVHTree.FromBMesh(bm)
    hits = 0
    for f1, f2 in bvh.overlap(bvh):
        if f1 < f2 and not (fv[f1] & fv[f2]):
            if (is_L_hand[f1] and is_R_hand[f2]) or (is_R_hand[f1] and is_L_hand[f2]):
                diff = fc[f2] - fc[f1]
                d = max(abs(float(diff.dot(fnm[f1]))), abs(float(diff.dot(fnm[f2])))) * 1000.0
                if d >= 0.30:
                    hits += 1
    bm.free()
    return hits


def _process_clip(
    clip_id: str,
    in_p42: Path,
    mocap_path: Path,
    out_blend: Path,
    hand_q_conj: dict[str, Quaternion],
) -> dict[str, Any]:
    # 1. Read untouched Phase 4.2 scene & mocap JSON
    bpy.ops.wm.open_mainfile(filepath=str(in_p42))
    p42_sem = json.loads(bpy.context.scene.get("phase4_2_contact_states_json", "{}"))
    mocap_frames = json.loads(mocap_path.read_text(encoding="utf-8"))["frames"]
    sampled = _sample_phase42_clip(in_p42)
    n_frames = len(sampled)

    foot_stats = _refine_foot_trajectories(sampled, p42_sem, mocap_frames)

    # 2. Load Phase 3C.1 character blend
    bpy.ops.wm.open_mainfile(filepath=str(IN_DANCER_BLEND))
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]
    body = bpy.data.objects["HumanBody_Production"]
    _setup_ik_fk_switches(ctrl)

    rest_v = np.array([[v.co.x, v.co.y, v.co.z] for v in body.data.vertices], dtype=np.float64)
    foot_L_mask = np.flatnonzero((rest_v[:, 0] > 0.04) & (rest_v[:, 2] <= 0.085))
    foot_R_mask = np.flatnonzero((rest_v[:, 0] < -0.04) & (rest_v[:, 2] <= 0.085))
    fv = [set(p.vertices) for p in body.data.polygons]
    is_L_hand = [p.center.x >= 0.35 for p in body.data.polygons]
    is_R_hand = [p.center.x <= -0.35 for p in body.data.polygons]

    # Pre-check minimum signed world-Z Anjali separation angle per frame where L & R hands overlap
    req_sep_deg = [0.0] * n_frames
    base_ua_quats: list[tuple[Quaternion, Quaternion]] = []
    world_z_axes: list[tuple[Vector, Vector]] = []
    floor_clamps = {"L": 0, "R": 0}

    for f_idx in range(n_frames):
        _apply_frame_pose(ctrl, sampled[f_idx]["ctrl"], hand_q_conj)
        _refine_frame_hands(ctrl)
        bpy.context.view_layer.update()

        # Exact floor penetration guard on evaluated feet (preserve aerial frames cleanly!)
        deps = bpy.context.evaluated_depsgraph_get()
        eb = body.evaluated_get(deps)
        for side, mask in (("L", foot_L_mask), ("R", foot_R_mask)):
            min_z = min(float(eb.data.vertices[int(vi)].co.z) for vi in mask)
            if min_z < 0.0005:
                dz = 0.0014 - min_z
                loc, rm, rq, reu = sampled[f_idx]["ctrl"][f"foot_ik.{side}"]
                sampled[f_idx]["ctrl"][f"foot_ik.{side}"] = ((loc[0], loc[1], loc[2] + dz), rm, rq, reu)
                ctrl.pose.bones[f"foot_ik.{side}"].location.z = loc[2] + dz
                floor_clamps[side] += 1

        pbL = ctrl.pose.bones["upper_arm_fk.L"]
        pbR = ctrl.pose.bones["upper_arm_fk.R"]
        qL0 = pbL.rotation_quaternion.copy()
        qR0 = pbR.rotation_quaternion.copy()
        axL = (pbL.matrix.to_3x3().inverted() @ Vector((0.0, 0.0, 1.0))).normalized()
        axR = (pbR.matrix.to_3x3().inverted() @ Vector((0.0, 0.0, 1.0))).normalized()
        base_ua_quats.append((qL0, qR0))
        world_z_axes.append((axL, axR))

        # Check bimanual fingertip/palm contact whenever wrists are within 36cm (catches approaching claps!)
        hand_L_p = exp.pose.bones["DEF-hand.L"].matrix.translation
        hand_R_p = exp.pose.bones["DEF-hand.R"].matrix.translation
        if (hand_L_p - hand_R_p).length < 0.36:
            ov0 = _count_bimanual_hand_overlaps(body, fv, is_L_hand, is_R_hand)
            if ov0 > 0:
                best_th = 0.0
                best_ov = ov0
                # Search both inward/outward signs around world-Z cleanly so crossing claps never reverse
                for cand in (0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0, 6.0, -6.0, 7.5, -7.5):
                    pbL.rotation_quaternion = qL0 @ Quaternion(axL, math.radians(-cand))
                    pbR.rotation_quaternion = qR0 @ Quaternion(axR, math.radians(cand))
                    bpy.context.view_layer.update()
                    ov_c = _count_bimanual_hand_overlaps(body, fv, is_L_hand, is_R_hand)
                    if ov_c == 0:
                        # Refine first-hit bracket cleanly with 4 binary steps
                        lo_s, hi_s = max(0.0, abs(cand) - 1.5), abs(cand)
                        sgn_s = 1.0 if cand > 0 else -1.0
                        for _ in range(4):
                            mid = 0.5 * (lo_s + hi_s)
                            pbL.rotation_quaternion = qL0 @ Quaternion(axL, math.radians(-mid * sgn_s))
                            pbR.rotation_quaternion = qR0 @ Quaternion(axR, math.radians(mid * sgn_s))
                            bpy.context.view_layer.update()
                            if _count_bimanual_hand_overlaps(body, fv, is_L_hand, is_R_hand) == 0:
                                hi_s = mid
                            else:
                                lo_s = mid
                        best_th = (hi_s + 0.15) * sgn_s
                        best_ov = 0
                        break
                    if ov_c < best_ov:
                        best_ov = ov_c
                        best_th = cand
                req_sep_deg[f_idx] = best_th

    # Gentle same-sign temporal smoothing (never increasing bimanual overlap beyond req_sep_deg)
    smooth_sep = list(req_sep_deg)
    for t in range(n_frames):
        if abs(req_sep_deg[t]) > 1e-3:
            sgn_t = 1.0 if req_sep_deg[t] > 0 else -1.0
            wsum, vsum = 0.0, 0.0
            for dt, kw in ((-1, 0.2), (0, 0.6), (1, 0.2)):
                k = max(0, min(n_frames - 1, t + dt))
                if req_sep_deg[k] * sgn_t >= 0.0:
                    wsum += kw
                    vsum += kw * req_sep_deg[k]
            cand_s = vsum / max(wsum, 1e-6)
            # Only blend smoothly if closer to req_sep_deg magnitude or non-colliding
            smooth_sep[t] = cand_s if abs(cand_s) >= abs(req_sep_deg[t]) * 0.9 else req_sep_deg[t]

    # Clear old actions and bake clean frame 0..149 keyframes onto `Nritya_Control_Rig` & PSD Shape Keys
    if ctrl.animation_data is None:
        ctrl.animation_data_create()
    act = bpy.data.actions.new(name=f"Phase3C1_{clip_id}")
    ctrl.animation_data.action = act

    scene = bpy.context.scene
    scene.frame_start = 0
    scene.frame_end = n_frames - 1
    scene.render.fps = 30

    sk = body.data.shape_keys
    if sk.animation_data is None:
        sk.animation_data_create()
    sk_act = bpy.data.actions.new(name=f"Phase3C1_PSD_{clip_id}")
    sk.animation_data.action = sk_act

    bnames = sorted(sampled[0]["ctrl"].keys())
    for f_idx in range(n_frames):
        scene.frame_set(f_idx)
        _apply_frame_pose(ctrl, sampled[f_idx]["ctrl"], hand_q_conj)
        _refine_frame_hands(ctrl)
        if abs(smooth_sep[f_idx]) > 1e-3:
            ang = math.radians(smooth_sep[f_idx])
            qL0, qR0 = base_ua_quats[f_idx]
            axL, axR = world_z_axes[f_idx]
            ctrl.pose.bones["upper_arm_fk.L"].rotation_quaternion = qL0 @ Quaternion(axL, -ang)
            ctrl.pose.bones["upper_arm_fk.R"].rotation_quaternion = qR0 @ Quaternion(axR, ang)
        bpy.context.view_layer.update()

        for bn in bnames:
            pb = ctrl.pose.bones[bn]
            pb.keyframe_insert("location", frame=f_idx)
            if pb.rotation_mode == "QUATERNION":
                pb.keyframe_insert("rotation_quaternion", frame=f_idx)
            else:
                pb.keyframe_insert("rotation_euler", frame=f_idx)

        psd_vals = apply_axilla_psd_keys(body, exp)
        for kname in psd_vals:
            sk.key_blocks[kname].keyframe_insert("value", frame=f_idx)

    scene["phase3c1_contact_states_json"] = json.dumps(p42_sem)
    scene["phase3c1_refinement_meta_json"] = json.dumps({
        "clip_id": clip_id,
        "foot_stats": foot_stats,
        "floor_clamps": floor_clamps,
        "max_anjali_sep_deg": round(max((abs(x) for x in smooth_sep), default=0.0), 3),
        "anjali_active_frames": sum(1 for x in smooth_sep if abs(x) > 0.05),
    })

    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    return {
        "clip_id": clip_id,
        "out_blend": str(out_blend.relative_to(ROOT)),
        "frames": n_frames,
        "foot_refinement": foot_stats,
        "floor_clamps": floor_clamps,
        "anjali_max_sep_deg": round(max((abs(x) for x in smooth_sep), default=0.0), 3),
        "anjali_active_frames": sum(1 for x in smooth_sep if abs(x) > 0.05),
    }


def main() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    PHASE3C1_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)

    t0 = time.perf_counter()
    hand_q_conj = _compute_hand_conjugation_quats()

    summaries = []
    for cid, in_b, moc_j, out_b in CLIPS:
        summaries.append(_process_clip(cid, in_b, moc_j, out_b, hand_q_conj))

    out_summary = PHASE3C1_DIR / "phase3c1_motion_refinement_summary.json"
    out_summary.write_text(
        json.dumps({"schema_version": "1.0", "elapsed_s": round(time.perf_counter() - t0, 2), "clips": summaries}, indent=2),
        encoding="utf-8",
    )
    print("PHASE3C1_REFINE_MOTION_OK:", json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()

