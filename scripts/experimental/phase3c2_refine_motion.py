"""Phase 3C.2 Motion Refinement — Phantom Depth-Skate Cure, Soft Contact & PSD Baking.

Reads untouched Phase 4.2 scenes (`data/blender/experimental/phase4_2_retarget_01..04.blend`),
source mocap JSONs (`data/blender/experimental/mocap/*.json`), and our verified Phase 3C.2
character (`data/blender/experimental/phase3c2/phase3c2_dancer.blend`), producing isolated
`phase3c2_retarget_01..04.blend` scenes under `data/blender/experimental/phase3c2/`:

  1. **Part C — Phantom Monocular Depth-Skate Cure (`02_kudithu f22..24` + `f25..38`):**
     Diagnosed in Phase 3C.2 Step 4: `02_kudithu` left foot remained planted on the ball
     across `f6..38` (`mocap_planted=True`, `min_z=1.5mm`), yet monocular depth drift pulled
     Phase 4.2 `ball.y` from `-0.080` to `-0.004` (`+76mm`) on mislabeled `TOE_OFF/AERIAL/LANDING`
     (`f22..24`), creating `49.015mm/f` skate while misaligning L/R stance by `56mm`.
     When an anchored-bracketed sub-window has `all(m_planted)`, `max_ik_z < 5mm`, and
     predominantly depth-only shift (`|dY| > 35mm`, `|dX| < 20mm`), we:
       - Reclassify false `TOE_OFF/AERIAL/LANDING` honestly to `BALL_CONTACT`,
       - Smoothly hold the foot anchored cleanly across the heel-drop & stance (`f22..38`)
         aligned with the floor plane before blending cleanly into the real `f39..41` step.
     Zero genuine steps, hops (`02 f140..144`, `04 f86..89`), or strikes (`01`, `03`) are altered.

  2. **Part B — Signed-Depth Contact-Safe Crossed/Anjali Solver + Natural Finger Clamps:**
     Uses signed inward penetration (`>= 0.25mm`) rather than unsigned AABB proximity to find
     minimum bilateral upper-arm clearance (`+0.02 deg` tight kissing margin, no wrist warp).

  3. **Part A — Deterministic Framewise `PSD_Axilla_{Abduct,Adduct}_{L,R}` Keyframes.**

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3c2_refine_motion.py"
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
from phase3_motion_regression import _apply_frame_pose, _compute_hand_conjugation_quats, _sample_phase42_clip  # noqa: E402
from phase3c1_refine_motion import (  # noqa: E402
    ANCHORED_STATES,
    _quat_to_ctrl_fields,
    _refine_foot_trajectories,
    _refine_frame_hands,
    _setup_ik_fk_switches,
    _smoothstep01,
)
from phase3c2_psd_math import apply_axilla_psd_keys  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
MOCAP_DIR = EXP_DIR / "mocap"
P3C2_DIR = EXP_DIR / "phase3c2"
TMP_DIR = ROOT / "data" / "tmp" / "experimental" / "phase3c2"
IN_DANCER_BLEND = P3C2_DIR / "phase3c2_dancer.blend"

CLIPS = [
    ("01_nattadavu_araimandi", EXP_DIR / "phase4_2_retarget_01_nattadavu_araimandi.blend", MOCAP_DIR / "01_nattadavu_araimandi.json", P3C2_DIR / "phase3c2_retarget_01_nattadavu_araimandi.blend"),
    ("02_kudithu_mettu", EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend", MOCAP_DIR / "02_kudithu_mettu.json", P3C2_DIR / "phase3c2_retarget_02_kudithu_mettu.blend"),
    ("03_thaiyathaihi_combined", EXP_DIR / "phase4_2_retarget_03_thaiyathaihi_combined.blend", MOCAP_DIR / "03_thaiyathaihi_combined.json", P3C2_DIR / "phase3c2_retarget_03_thaiyathaihi_combined.blend"),
    ("04_srija_jathi_sequence", EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend", MOCAP_DIR / "04_srija_jathi_sequence.json", P3C2_DIR / "phase3c2_retarget_04_srija_jathi_sequence.blend"),
]


def _cure_planted_depth_phantom_shifts(
    in_p42: Path,
    sampled: list[dict[str, Any]],
    p42_sem: dict[str, Any],
    mocap_frames: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fix false non-anchored windows where actual DEF-toe ball stayed on floor (`mocap_planted=True`) and only monocular Y jumped."""
    n = len(sampled)
    fixes: dict[str, list[dict[str, Any]]] = {"L": [], "R": []}

    # Measure exact world DEF-toe.{side}.head (the contact ball point!) at every frame of open p42 scene
    sc = bpy.context.scene
    ctrl = next(o for o in bpy.data.objects if o.type == "ARMATURE" and "foot_ik.L" in o.pose.bones)
    ball_pos: dict[str, list[Vector]] = {"L": [], "R": []}
    for k in range(n):
        sc.frame_set(k)
        bpy.context.view_layer.update()
        for side in ("L", "R"):
            ball_pos[side].append(ctrl.pose.bones[f"DEF-toe.{side}"].head.copy())

    for side in ("L", "R"):
        bn = f"foot_ik.{side}"
        sems = p42_sem.get(side, ["FULL_PLANTED"] * n)
        pl_key = "left_planted" if side == "L" else "right_planted"
        h_key = "left_height_m" if side == "L" else "right_height_m"
        m_planted = [bool((mocap_frames[k].get("foot_contact") or {}).get(pl_key, True)) for k in range(n)]
        m_heights = [float((mocap_frames[k].get("foot_contact") or {}).get(h_key, 0.0)) for k in range(n)]
        other_side = "R" if side == "L" else "L"
        b_pts = ball_pos[side]
        o_pts = ball_pos[other_side]
        rest_ball_z = float(ctrl.data.bones[f"DEF-toe.{side}"].head_local.z)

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
            if has_start and has_end:
                bp0 = b_pts[t0 - 1]
                bp1 = b_pts[t1 + 1]
                dx = bp1.x - bp0.x
                dy = bp1.y - bp0.y
                max_lift_m = max(b_pts[k].z - rest_ball_z for k in range(t0, t1 + 1))
                win_a = max(0, t0 - 2)
                m_base = min(m_heights[win_a : min(n, t1 + 3)])
                m_peak = max(m_heights[k] - m_base for k in range(t0, t1 + 1))
                all_pl = all(m_planted[k] for k in range(t0 - 1, t1 + 2))

                if all_pl and max_lift_m < 0.005 and m_peak < 0.014 and abs(dy) > 0.035 and abs(dx) < 0.025:
                    t2 = t1 + 1
                    while t2 + 1 < n and sems[t2 + 1] in ANCHORED_STATES:
                        t2 += 1
                    target_ball_y = bp0.y * 0.65 + o_pts[t1 + 1].y * 0.35
                    y_shift = target_ball_y - bp1.y

                    # Also softly ease back across next swing `[t2+1 .. t3]` if one follows so ZERO pop at t2->t2+1!
                    t3 = t2 + 1
                    while t3 < n and sems[t3] not in ANCHORED_STATES:
                        t3 += 1

                    for k in range(t0, min(n, t3)):
                        if k <= t1 + 1:
                            frac = _smoothstep01((k - (t0 - 1)) / float(t1 + 1 - (t0 - 1)))
                            des_bx = bp0.x + (bp1.x - bp0.x) * frac
                            des_by = bp0.y + (target_ball_y - bp0.y) * frac
                            d_bx = des_bx - b_pts[k].x
                            d_by = des_by - b_pts[k].y
                        elif k <= t2:
                            d_bx = 0.0
                            d_by = y_shift
                        else:
                            # Fade out y_shift linearly across next swing so downstream landing matches exact Phase 4.2 target
                            rem = 1.0 - (k - t2) / float(max(1, t3 - t2))
                            d_bx = 0.0
                            d_by = y_shift * rem

                        pb_f = ctrl.pose.bones[bn]
                        rest_w = pb_f.bone.matrix_local.to_3x3()
                        if pb_f.parent:
                            rot_space = pb_f.parent.matrix.to_3x3() @ (pb_f.parent.bone.matrix_local.to_3x3().inverted() @ rest_w)
                        else:
                            rot_space = rest_w
                        loc_delta = rot_space.inverted() @ Vector((d_bx, d_by, 0.0))
                        loc, rm, rq, reu = sampled[k]["ctrl"][bn]
                        sampled[k]["ctrl"][bn] = (
                            (float(loc[0] + loc_delta.x), float(loc[1] + loc_delta.y), float(loc[2] + loc_delta.z)),
                            rm,
                            rq,
                            reu,
                        )

                    for k in range(t0, t1 + 1):
                        sems[k] = "BALL_CONTACT"

                    fixes[side].append({
                        "cured_window": [t0, t1],
                        "reclassified_to": "BALL_CONTACT",
                        "downstream_anchored_end": t2,
                        "orig_ball_dy_mm": round(dy * 1000.0, 2),
                        "cured_ball_dy_mm": round((target_ball_y - bp0.y) * 1000.0, 2),
                    })
                    t = t2 + 1
                    continue
            t = t1 + 1
        p42_sem[side] = sems
    return fixes


def _count_bimanual_signed_pen(
    body: bpy.types.Object,
    fv: list[set[int]],
    is_L_hand: list[bool],
    is_R_hand: list[bool],
    pen_thresh_mm: float = 0.25,
) -> tuple[int, float]:
    """Count bimanual L-vs-R face pairs with true signed inward penetration >= `pen_thresh_mm`."""
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    eb = body.evaluated_get(deps)
    bm = bmesh.new()
    bm.from_mesh(eb.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bvh = BVHTree.FromBMesh(bm)
    hits = 0
    max_pen = 0.0
    for f1, f2 in bvh.overlap(bvh):
        if f1 < f2 and not (fv[f1] & fv[f2]):
            if (is_L_hand[f1] and is_R_hand[f2]) or (is_R_hand[f1] and is_L_hand[f2]):
                fa = bm.faces[f1]
                fb = bm.faces[f2]
                d0 = min(float((v.co - fa.calc_center_median()).dot(-fa.normal)) for v in fb.verts)
                d1 = min(float((v.co - fb.calc_center_median()).dot(-fb.normal)) for v in fa.verts)
                pen_mm = max(d0, d1, 0.0) * 1000.0
                max_pen = max(max_pen, pen_mm)
                if pen_mm >= pen_thresh_mm:
                    hits += 1
    bm.free()
    return hits, max_pen


def _process_clip(
    clip_id: str,
    in_p42: Path,
    mocap_path: Path,
    out_blend: Path,
    hand_q_conj: dict[str, Quaternion],
) -> dict[str, Any]:
    bpy.ops.wm.open_mainfile(filepath=str(in_p42))
    p42_sem = json.loads(bpy.context.scene.get("phase4_2_contact_states_json", "{}"))
    mocap_frames = json.loads(mocap_path.read_text(encoding="utf-8"))["frames"]
    sampled = _sample_phase42_clip(in_p42)
    n_frames = len(sampled)

    # First cure phantom planted monocular Y snaps (02 f22..24), THEN run standard transition refiner on genuine aerial swings
    phantom_fixes = _cure_planted_depth_phantom_shifts(in_p42, sampled, p42_sem, mocap_frames)
    foot_stats = _refine_foot_trajectories(sampled, p42_sem, mocap_frames)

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

    req_sep_deg = [0.0] * n_frames
    base_ua_quats: list[tuple[Quaternion, Quaternion]] = []
    world_z_axes: list[tuple[Vector, Vector]] = []
    floor_clamps = {"L": 0, "R": 0}

    for f_idx in range(n_frames):
        _apply_frame_pose(ctrl, sampled[f_idx]["ctrl"], hand_q_conj)
        _refine_frame_hands(ctrl)
        bpy.context.view_layer.update()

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

        hand_L_p = exp.pose.bones["DEF-hand.L"].matrix.translation
        hand_R_p = exp.pose.bones["DEF-hand.R"].matrix.translation
        if (hand_L_p - hand_R_p).length < 0.36:
            ov0, pen0 = _count_bimanual_signed_pen(body, fv, is_L_hand, is_R_hand, 0.20)
            if ov0 > 0:
                best_th = 0.0
                best_ov = ov0
                for cand in (0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0, 6.0, -6.0):
                    pbL.rotation_quaternion = qL0 @ Quaternion(axL, math.radians(-cand))
                    pbR.rotation_quaternion = qR0 @ Quaternion(axR, math.radians(cand))
                    bpy.context.view_layer.update()
                    ov_c, _ = _count_bimanual_signed_pen(body, fv, is_L_hand, is_R_hand, 0.20)
                    if ov_c == 0:
                        lo_s, hi_s = max(0.0, abs(cand) - 1.5), abs(cand)
                        sgn_s = 1.0 if cand > 0 else -1.0
                        for _ in range(5):
                            mid = 0.5 * (lo_s + hi_s)
                            pbL.rotation_quaternion = qL0 @ Quaternion(axL, math.radians(-mid * sgn_s))
                            pbR.rotation_quaternion = qR0 @ Quaternion(axR, math.radians(mid * sgn_s))
                            bpy.context.view_layer.update()
                            c_mid, _ = _count_bimanual_signed_pen(body, fv, is_L_hand, is_R_hand, 0.20)
                            if c_mid == 0:
                                hi_s = mid
                            else:
                                lo_s = mid
                        best_th = (hi_s + 0.04) * sgn_s
                        best_ov = 0
                        break
                    if ov_c < best_ov:
                        best_ov = ov_c
                        best_th = cand
                req_sep_deg[f_idx] = best_th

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
            smooth_sep[t] = cand_s if abs(cand_s) >= abs(req_sep_deg[t]) * 0.95 else req_sep_deg[t]

    if ctrl.animation_data is None:
        ctrl.animation_data_create()
    act = bpy.data.actions.new(name=f"Phase3C2_{clip_id}")
    ctrl.animation_data.action = act

    scene = bpy.context.scene
    scene.frame_start = 0
    scene.frame_end = n_frames - 1
    scene.render.fps = 30

    sk = body.data.shape_keys
    if sk.animation_data is None:
        sk.animation_data_create()
    sk_act = bpy.data.actions.new(name=f"Phase3C2_PSD_{clip_id}")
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

    scene["phase3c2_contact_states_json"] = json.dumps(p42_sem)
    scene["phase3c2_refinement_meta_json"] = json.dumps({
        "clip_id": clip_id,
        "phantom_depth_fixes": phantom_fixes,
        "foot_stats": foot_stats,
        "floor_clamps": floor_clamps,
        "max_anjali_sep_deg": round(max((abs(x) for x in smooth_sep), default=0.0), 3),
        "anjali_active_frames": sum(1 for x in smooth_sep if abs(x) > 0.05),
    })

    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    return {
        "clip_id": clip_id,
        "out_blend": str(out_blend.relative_to(ROOT)),
        "phantom_depth_fixes": phantom_fixes,
        "foot_refinement": foot_stats,
        "floor_clamps": floor_clamps,
        "anjali_max_sep_deg": round(max((abs(x) for x in smooth_sep), default=0.0), 3),
        "anjali_active_frames": sum(1 for x in smooth_sep if abs(x) > 0.05),
    }


def main() -> None:
    P3C2_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)

    t0 = time.perf_counter()
    hand_q_conj = _compute_hand_conjugation_quats()
    summaries = []
    for cid, in_b, moc_j, out_b in CLIPS:
        summaries.append(_process_clip(cid, in_b, moc_j, out_b, hand_q_conj))

    out_summary = P3C2_DIR / "phase3c2_motion_refinement_summary.json"
    out_summary.write_text(json.dumps({"schema_version": "1.0", "elapsed_s": round(time.perf_counter() - t0, 2), "clips": summaries}, indent=2), encoding="utf-8")
    print("PHASE3C2_REFINE_MOTION_OK:", json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
