"""Phase 4 Quantitative Motion-Retargeting Validation & Multi-View Sequence Renderer.

Evaluates every frame (under strict Linear Blend Skinning `use_deform_preserve_volume = False`)
for each retargeted Phase 4 clip (`phase4_retarget_<clip_id>.blend` + `mocap/<clip_id>.json`).

Measures honestly:
  - Foot skating during detected stance phases (mm/frame & total stance interval drift)
  - Foot-floor penetration (`min_vertex_z_m < -0.002 m`)
  - Joint positional/angular discontinuities & temporal jerk
  - Root-motion discontinuities
  - Knee/elbow/shoulder deformation (edge stretch/compression, BVH leotard pokethrough,
    non-adjacent self-intersections under combined movement)
  - Source vs retargeted trajectory correlation & bone chord orientation error
    (separating frontal 2D plane agreement vs monocular 3D depth divergence)
  - Left/right limb symmetry & invalid/missing frame accounting

Produces:
  - `data/blender/experimental/phase4_retarget_report.json`
  - Short continuous motion sequences + contact-sheet strips across all 6 camera views
    (Front, Side, Three-Quarter, Feet Close-up, Knees Close-up, Shoulders & Hands Close-up)
    under `data/blender/experimental/renders/phase4/`.

Usage:
    D:\\blender\\blender.exe -b "D:\\dance clone\\data\\blender\\experimental\\phase2_rigged_dancer.blend" ^
      --factory-startup --python-exit-code 1 -P "scripts/experimental/phase4_validate.py" -- [--clip <clip_id>] [--skip-renders]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
MOCAP_DIR = EXP_DIR / "mocap"
RENDER_BASE = EXP_DIR / "renders" / "phase4"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"
MANIFEST_PATH = EXP_DIR / "bone_mapping_manifest.json"
REPORT_PATH = EXP_DIR / "phase4_retarget_report.json"

MP_L_SH, MP_R_SH = 11, 12
MP_L_EL, MP_R_EL = 13, 14
MP_L_WR, MP_R_WR = 15, 16
MP_L_HP, MP_R_HP = 23, 24
MP_L_KN, MP_R_KN = 25, 26
MP_L_AN, MP_R_AN = 27, 28


def _ensure_d_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    RENDER_BASE.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3:
        return None
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-6 or sb < 1e-6:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def _angle_deg(v1: Vector, v2: Vector) -> float:
    n1 = v1.length
    n2 = v2.length
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    c = max(-1.0, min(1.0, float(v1.dot(v2) / (n1 * n2))))
    return math.degrees(math.acos(c))


def _angle_xz_deg(v1: Vector, v2: Vector) -> float:
    """Frontal camera plane (X, Z) projection angle in degrees (monocular depth-free check)."""
    p1 = Vector((v1.x, v1.z))
    p2 = Vector((v2.x, v2.z))
    if p1.length < 1e-5 or p2.length < 1e-5:
        return 0.0
    c = max(-1.0, min(1.0, float(p1.normalized().dot(p2.normalized()))))
    return math.degrees(math.acos(c))


def _configure_render(samples: int = 16, width: int = 640, height: int = 800) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = samples
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"


def _compute_mesh_bvh_checks(
    body_obj: bpy.types.Object,
    leo_obj: bpy.types.Object,
    leotard_mask: np.ndarray,
) -> tuple[int, float, int]:
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    b_mesh = body_obj.evaluated_get(deps).to_mesh()
    b_verts = [v.co.copy() for v in b_mesh.vertices]

    sol_mod = next((m for m in leo_obj.modifiers if m.type == "SOLIDIFY"), None)
    sol_was = sol_mod.show_viewport if sol_mod else False
    if sol_mod:
        sol_mod.show_viewport = False
        deps.update()

    bvh_leo = BVHTree.FromObject(leo_obj, deps)
    pokethrough_count = 0
    min_clearance_mm = 999.0
    for vi in np.where(leotard_mask)[0]:
        pt = b_verts[vi]
        loc, norm, _, _ = bvh_leo.find_nearest(pt)
        if loc is not None and norm is not None:
            dist_mm = float((loc - pt).dot(norm)) * 1000.0
            if dist_mm < min_clearance_mm:
                min_clearance_mm = dist_mm
            if dist_mm < -0.5:
                pokethrough_count += 1

    if sol_mod:
        sol_mod.show_viewport = sol_was
        deps.update()

    bvh_body = BVHTree.FromObject(body_obj, deps)
    raw_overlaps = bvh_body.overlap(bvh_body)
    non_adjacent = 0
    if raw_overlaps:
        poly_verts = [set(p.vertices) for p in b_mesh.polygons]
        for i1, i2 in raw_overlaps:
            if i1 >= i2:
                continue
            if not (poly_verts[i1] & poly_verts[i2]):
                non_adjacent += 1

    body_obj.evaluated_get(deps).to_mesh_clear()
    return pokethrough_count, round(min_clearance_mm, 3), non_adjacent


def _continuous_runs(flags: list[bool]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, val in enumerate(flags):
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start >= 2:
                runs.append((start, i - 1))
            start = None
    if start is not None and len(flags) - start >= 2:
        runs.append((start, len(flags) - 1))
    return runs


def validate_clip(blend_path: Path, mocap_path: Path, skip_renders: bool = False) -> dict[str, Any]:
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    rig_obj = bpy.data.objects["Experimental_Dancer_Rig"]
    body_obj = bpy.data.objects["HumanBody_Base"]
    leo_obj = bpy.data.objects["Practice_Leotard"]

    # Verify strict LBS & 75-bone manifest match
    lbs_violations = []
    for mobj in bpy.data.objects:
        for mod in mobj.modifiers:
            if mod.type == "ARMATURE" and mod.use_deform_preserve_volume:
                lbs_violations.append(f"{mobj.name}:{mod.name}")
                mod.use_deform_preserve_volume = False

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_def = {b["blender_deform_bone"] for b in manifest["bones"]}
    actual_def = {b.name for b in rig_obj.data.bones if b.use_deform}
    manifest_ok = expected_def == actual_def

    mocap = json.loads(mocap_path.read_text(encoding="utf-8"))
    clip_id = mocap["clip_id"]
    fps = float(mocap["fps"])
    dt = 1.0 / fps
    frames = mocap["frames"]
    n_frames = len(frames)

    # Rest edge lengths & leotard vertex mask (computed from undeformed mesh data)
    rest_edges = np.array(
        [(body_obj.data.vertices[e.vertices[0]].co - body_obj.data.vertices[e.vertices[1]].co).length for e in body_obj.data.edges],
        dtype=np.float64,
    )
    vg_names = [vg.name for vg in body_obj.vertex_groups]
    sp_idx = {vg_names.index(n) for n in ("DEF-spine.001", "DEF-spine.002", "DEF-spine.003", "DEF-pelvis.L", "DEF-pelvis.R") if n in vg_names}
    leo_mask = np.zeros(len(body_obj.data.vertices), dtype=bool)
    for vi, v in enumerate(body_obj.data.vertices):
        if 0.68 <= v.co.z <= 1.33:
            if any(g.group in sp_idx and g.weight > 0.25 for g in v.groups):
                leo_mask[vi] = True

    rest_foot_z = {
        "L": float(rig_obj.data.bones["DEF-foot.L"].head_local.z),
        "R": float(rig_obj.data.bones["DEF-foot.R"].head_local.z),
    }

    # Storage for frame trajectories
    pelvis_pos: list[np.ndarray] = []
    foot_head: dict[str, list[np.ndarray]] = {"L": [], "R": []}
    toe_tail: dict[str, list[np.ndarray]] = {"L": [], "R": []}
    joint_pos: dict[str, list[np.ndarray]] = {k: [] for k in ("knee_L", "knee_R", "sh_L", "sh_R", "el_L", "el_R", "wr_L", "wr_R")}
    ret_knee_deg: dict[str, list[float]] = {"L": [], "R": []}
    src_knee_deg: dict[str, list[float]] = {"L": [], "R": []}
    ret_elbow_deg: dict[str, list[float]] = {"L": [], "R": []}
    ret_sh_elev_deg: dict[str, list[float]] = {"L": [], "R": []}
    ret_hip_z: list[float] = []
    src_hip_z: list[float] = []
    ret_foot_lift: dict[str, list[float]] = {"L": [], "R": []}
    src_foot_lift: dict[str, list[float]] = {"L": [], "R": []}
    planted_flags: dict[str, list[bool]] = {"L": [], "R": []}

    bone_vecs_history: dict[str, list[Vector]] = {k: [] for k in ("uarm_L", "uarm_R", "farm_L", "farm_R", "thigh_L", "thigh_R", "shin_L", "shin_R")}
    orient_3d_err: dict[str, list[float]] = {k: [] for k in ("uarm_L", "uarm_R", "farm_L", "farm_R", "thigh_L", "thigh_R", "shin_L", "shin_R")}
    orient_2d_err: dict[str, list[float]] = {k: [] for k in ("uarm_L", "uarm_R", "farm_L", "farm_R", "thigh_L", "thigh_R", "shin_L", "shin_R")}
    limb_len_diff_max_mm = 0.0

    min_z_per_frame: list[float] = []
    max_stretch_per_frame: list[float] = []
    min_comp_per_frame: list[float] = []
    edges_gt_18: list[int] = []
    edges_lt_04: list[int] = []
    frame_idx_stretch: list[tuple[float, int]] = []
    bvh_sample_frames = set(range(0, n_frames, 10))

    scene = bpy.context.scene
    for f_idx, fr in enumerate(frames):
        scene.frame_set(f_idx)
        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        pb = rig_obj.pose.bones

        p_root = pb["DEF-spine"].head
        pelvis_pos.append(np.array([p_root.x, p_root.y, p_root.z]))
        hip_c_ret = 0.5 * (pb["DEF-thigh.L"].head + pb["DEF-thigh.R"].head)
        ret_hip_z.append(float(hip_c_ret.z))

        for s in ("L", "R"):
            ank = pb[f"DEF-foot.{s}"].head
            toe = pb[f"DEF-toe.{s}"].tail
            kn = pb[f"DEF-shin.{s}"].head
            hp = pb[f"DEF-thigh.{s}"].head
            sh = pb[f"DEF-upper_arm.{s}"].head
            el = pb[f"DEF-forearm.{s}"].head
            wr = pb[f"DEF-hand.{s}"].head

            foot_head[s].append(np.array([ank.x, ank.y, ank.z]))
            toe_tail[s].append(np.array([toe.x, toe.y, toe.z]))
            joint_pos[f"knee_{s}"].append(np.array([kn.x, kn.y, kn.z]))
            joint_pos[f"sh_{s}"].append(np.array([sh.x, sh.y, sh.z]))
            joint_pos[f"el_{s}"].append(np.array([el.x, el.y, el.z]))
            joint_pos[f"wr_{s}"].append(np.array([wr.x, wr.y, wr.z]))
            ret_foot_lift[s].append(max(0.0, float(ank.z - rest_foot_z[s])))

            v_th = (kn - hp).normalized()
            v_sh = (ank - kn).normalized()
            v_ua = (el - sh).normalized()
            v_fa = (wr - el).normalized()
            v_tr = (pb["DEF-spine.003"].tail - pb["DEF-spine"].head).normalized()

            bone_vecs_history[f"thigh_{s}"].append(v_th)
            bone_vecs_history[f"shin_{s}"].append(v_sh)
            bone_vecs_history[f"uarm_{s}"].append(v_ua)
            bone_vecs_history[f"farm_{s}"].append(v_fa)

            ret_knee_deg[s].append(_angle_deg(v_th, v_sh))
            ret_elbow_deg[s].append(_angle_deg(v_ua, v_fa))
            ret_sh_elev_deg[s].append(_angle_deg(-v_tr, v_ua))

            # Verify strict segment length preservation on all 2-part DEF bones (no stretch drift)
            for bseg in (f"DEF-thigh.{s}", f"DEF-thigh.{s}.001", f"DEF-shin.{s}", f"DEF-shin.{s}.001", f"DEF-upper_arm.{s}", f"DEF-upper_arm.{s}.001", f"DEF-forearm.{s}", f"DEF-forearm.{s}.001"):
                cur_len = (pb[bseg].tail - pb[bseg].head).length
                rest_len = rig_obj.data.bones[bseg].length
                limb_len_diff_max_mm = max(limb_len_diff_max_mm, abs(cur_len - rest_len) * 1000.0)

        fc = fr["foot_contact"]
        planted_flags["L"].append(bool(fc.get("left_planted")) and float(fc.get("jump_height_m") or 0.0) < 0.015)
        planted_flags["R"].append(bool(fc.get("right_planted")) and float(fc.get("jump_height_m") or 0.0) < 0.015)
        src_foot_lift["L"].append(float(fc.get("left_height_m") or 0.0))
        src_foot_lift["R"].append(float(fc.get("right_height_m") or 0.0))

        if fr.get("valid") and fr.get("body_points_local_m"):
            pts = [Vector(p) for p in fr["body_points_local_m"]]
            src_hip_z.append(float(fr["root_translation_m"][2]))
            for s, i_hp, i_kn, i_an, i_sh, i_el, i_wr in (
                ("L", MP_L_HP, MP_L_KN, MP_L_AN, MP_L_SH, MP_L_EL, MP_L_WR),
                ("R", MP_R_HP, MP_R_KN, MP_R_AN, MP_R_SH, MP_R_EL, MP_R_WR),
            ):
                sv_th = pts[i_kn] - pts[i_hp]
                sv_sh = pts[i_an] - pts[i_kn]
                sv_ua = pts[i_el] - pts[i_sh]
                sv_fa = pts[i_wr] - pts[i_el]
                src_knee_deg[s].append(_angle_deg(sv_th, sv_sh))

                for key, sv, rv in (
                    (f"thigh_{s}", sv_th, bone_vecs_history[f"thigh_{s}"][-1]),
                    (f"shin_{s}", sv_sh, bone_vecs_history[f"shin_{s}"][-1]),
                    (f"uarm_{s}", sv_ua, bone_vecs_history[f"uarm_{s}"][-1]),
                    (f"farm_{s}", sv_fa, bone_vecs_history[f"farm_{s}"][-1]),
                ):
                    orient_3d_err[key].append(_angle_deg(sv, rv))
                    orient_2d_err[key].append(_angle_xz_deg(sv, rv))
        else:
            src_hip_z.append(float("nan"))
            for s in ("L", "R"):
                src_knee_deg[s].append(float("nan"))

        # Deformed LBS mesh edge stretch + floor Z per frame
        b_mesh = body_obj.evaluated_get(deps).to_mesh()
        verts_z = [v.co.z for v in b_mesh.vertices]
        min_z_per_frame.append(float(min(verts_z)))
        b_edges = np.array(
            [(b_mesh.vertices[e.vertices[0]].co - b_mesh.vertices[e.vertices[1]].co).length for e in b_mesh.edges],
            dtype=np.float64,
        )
        ratios = b_edges / rest_edges
        max_s = float(ratios.max())
        min_c = float(ratios.min())
        max_stretch_per_frame.append(max_s)
        min_comp_per_frame.append(min_c)
        edges_gt_18.append(int(np.sum(ratios > 1.8)))
        edges_lt_04.append(int(np.sum(ratios < 0.4)))
        frame_idx_stretch.append((max_s, f_idx))
        body_obj.evaluated_get(deps).to_mesh_clear()

    # Add peak-stretch, deep-squat, and high-arm frames into BVH inspection set
    frame_idx_stretch.sort(reverse=True)
    bvh_sample_frames.add(frame_idx_stretch[0][1])
    bvh_sample_frames.add(int(np.argmin(ret_hip_z)))
    bvh_sample_frames.add(int(np.argmax(ret_sh_elev_deg["L"])))
    bvh_sample_frames.add(int(np.argmax(ret_sh_elev_deg["R"])))

    worst_pokethrough = 0
    min_leo_clearance_mm = 999.0
    worst_self_intersections = 0
    for f_idx in sorted(bvh_sample_frames):
        scene.frame_set(f_idx)
        pk, cl_mm, si = _compute_mesh_bvh_checks(body_obj, leo_obj, leo_mask)
        worst_pokethrough = max(worst_pokethrough, pk)
        min_leo_clearance_mm = min(min_leo_clearance_mm, cl_mm)
        worst_self_intersections = max(worst_self_intersections, si)

    # 1. Foot skating metrics during stance intervals
    stance_metrics: dict[str, Any] = {}
    for s in ("L", "R"):
        ank_arr = np.array(foot_head[s])
        toe_arr = np.array(toe_tail[s])
        runs = _continuous_runs(planted_flags[s])
        step_skates_mm: list[float] = []
        interval_drifts_mm: list[float] = []
        toe_drifts_mm: list[float] = []
        for f0, f1 in runs:
            seg_xy = ank_arr[f0 : f1 + 1, :2]
            diffs = np.linalg.norm(np.diff(seg_xy, axis=0), axis=1) * 1000.0
            step_skates_mm.extend(diffs.tolist())
            drift = np.max(np.linalg.norm(seg_xy - seg_xy[0], axis=1)) * 1000.0
            interval_drifts_mm.append(float(drift))
            toe_xy = toe_arr[f0 : f1 + 1, :2]
            toe_drifts_mm.append(float(np.max(np.linalg.norm(toe_xy - toe_xy[0], axis=1)) * 1000.0))
        stance_metrics[s] = {
            "stance_intervals": len(runs),
            "stance_total_frames": int(sum(planted_flags[s])),
            "mean_step_skate_mm_per_frame": round(float(np.mean(step_skates_mm)) if step_skates_mm else 0.0, 3),
            "max_step_skate_mm_per_frame": round(float(np.max(step_skates_mm)) if step_skates_mm else 0.0, 3),
            "max_ankle_interval_drift_mm": round(float(np.max(interval_drifts_mm)) if interval_drifts_mm else 0.0, 3),
            "max_toe_interval_drift_mm": round(float(np.max(toe_drifts_mm)) if toe_drifts_mm else 0.0, 3),
        }

    # 2. Temporal jitter & discontinuities (joints + root + bone orientation steps)
    pelv_arr = np.array(pelvis_pos)
    pelv_step_mm = np.linalg.norm(np.diff(pelv_arr, axis=0), axis=1) * 1000.0
    pelv_accel_mm = np.linalg.norm(np.diff(pelv_arr, n=2, axis=0), axis=1) * 1000.0 if len(pelv_arr) > 3 else np.array([0.0])
    pelv_jerk_mps3 = np.linalg.norm(np.diff(pelv_arr, n=3, axis=0), axis=1) / (dt**3) if len(pelv_arr) > 4 else np.array([0.0])

    joint_disc: dict[str, Any] = {}
    for jname, pts_list in joint_pos.items():
        arr = np.array(pts_list)
        steps_mm = np.linalg.norm(np.diff(arr, axis=0), axis=1) * 1000.0
        accel_mm = np.linalg.norm(np.diff(arr, n=2, axis=0), axis=1) * 1000.0 if len(arr) > 3 else np.array([0.0])
        jerk = np.linalg.norm(np.diff(arr, n=3, axis=0), axis=1) / (dt**3) if len(arr) > 4 else np.array([0.0])
        spike_thresh = 60.0 if "wr" in jname or "el" in jname else 45.0
        joint_disc[jname] = {
            "max_step_mm": round(float(steps_mm.max()), 2),
            "p95_step_mm": round(float(np.percentile(steps_mm, 95)), 2),
            "max_accel_step_mm": round(float(accel_mm.max()), 2),
            "accel_spikes_gt_30mm": int(np.sum(accel_mm > 30.0)),
            "rms_jerk_mps3": round(float(np.sqrt(np.mean(jerk**2))), 2),
            "spikes_gt_thresh": int(np.sum(steps_mm > spike_thresh)),
        }

    bone_step_deg: dict[str, float] = {}
    for bname, vecs in bone_vecs_history.items():
        ang_steps = [_angle_deg(vecs[i], vecs[i + 1]) for i in range(len(vecs) - 1)]
        bone_step_deg[bname] = round(float(max(ang_steps)) if ang_steps else 0.0, 2)

    # 3. Source-vs-retargeted correlation & left/right symmetry
    valid_mask = np.array([not math.isnan(v) for v in src_hip_z])
    pelv_corr = _pearson(np.array(src_hip_z)[valid_mask], np.array(ret_hip_z)[valid_mask])
    knee_corr_l = _pearson(np.array(src_knee_deg["L"])[valid_mask], np.array(ret_knee_deg["L"])[valid_mask])
    knee_corr_r = _pearson(np.array(src_knee_deg["R"])[valid_mask], np.array(ret_knee_deg["R"])[valid_mask])
    foot_corr_l = _pearson(np.array(src_foot_lift["L"]), np.array(ret_foot_lift["L"]))
    foot_corr_r = _pearson(np.array(src_foot_lift["R"]), np.array(ret_foot_lift["R"]))

    lr_len_asym_mm = round(
        abs(
            (rig_obj.data.bones["DEF-foot.L"].head_local - rig_obj.data.bones["DEF-thigh.L"].head_local).length
            - (rig_obj.data.bones["DEF-foot.R"].head_local - rig_obj.data.bones["DEF-thigh.R"].head_local).length
        )
        * 1000.0,
        3,
    )

    araimandi_l = sum(1 for a in ret_knee_deg["L"] if 80.0 <= a <= 118.0)
    araimandi_r = sum(1 for a in ret_knee_deg["R"] if 80.0 <= a <= 118.0)

    # 4. Step 6 Motion Sequence Renders (6 required views + MP4 + 6-tile contact sheets)
    rendered_views: list[dict[str, Any]] = []
    if not skip_renders:
        rendered_views = _render_clip_sequences(clip_id, scene, rig_obj, frames, pelv_arr)

    return {
        "clip_id": clip_id,
        "blend_file": str(blend_path.relative_to(ROOT)),
        "source_fps": fps,
        "n_frames": n_frames,
        "valid_pose_frames": int(np.sum(valid_mask)),
        "invalid_pose_frames": int(n_frames - np.sum(valid_mask)),
        "left_hand_detected_ratio": round(sum(1 for f in frames if f.get("left_hand")) / max(1, n_frames), 3),
        "right_hand_detected_ratio": round(sum(1 for f in frames if f.get("right_hand")) / max(1, n_frames), 3),
        "manifest_75_bones_verified": manifest_ok,
        "lbs_strict_violations": lbs_violations,
        "limb_length_drift_max_mm": round(limb_len_diff_max_mm, 3),
        "rest_lr_leg_asymmetry_mm": lr_len_asym_mm,
        "foot_skating_during_stance": stance_metrics,
        "foot_floor_penetration": {
            "worst_min_vertex_z_m": round(float(min(min_z_per_frame)), 4),
            "worst_penetration_mm": round(max(0.0, -float(min(min_z_per_frame)) * 1000.0), 3),
            "frames_penetrating_gt_2mm": int(sum(1 for z in min_z_per_frame if z < -0.002)),
        },
        "root_motion": {
            "stage_x_range_m": [round(float(pelv_arr[:, 0].min()), 4), round(float(pelv_arr[:, 0].max()), 4)],
            "pelvis_z_range_m": [round(float(min(ret_hip_z)), 4), round(float(max(ret_hip_z)), 4)],
            "max_step_mm_per_frame": round(float(pelv_step_mm.max()), 2),
            "p95_step_mm_per_frame": round(float(np.percentile(pelv_step_mm, 95)), 2),
            "rms_jerk_mps3": round(float(np.sqrt(np.mean(pelv_jerk_mps3**2))), 2),
            "discontinuities_gt_40mm": int(np.sum(pelv_step_mm > 40.0)),
        },
        "joint_discontinuities_and_jitter": joint_disc,
        "max_bone_angular_step_deg_per_frame": bone_step_deg,
        "deformation_under_combined_movement": {
            "max_edge_stretch_ratio": round(float(max(max_stretch_per_frame)), 3),
            "min_edge_compression_ratio": round(float(min(min_comp_per_frame)), 3),
            "max_edges_gt_1_8x_in_any_frame": int(max(edges_gt_18)),
            "max_edges_lt_0_4x_in_any_frame": int(max(edges_lt_04)),
            "bvh_sampled_frames_count": len(bvh_sample_frames),
            "worst_leotard_pokethrough_verts": worst_pokethrough,
            "min_leotard_clearance_mm": min_leo_clearance_mm,
            "worst_body_non_adjacent_self_intersections": worst_self_intersections,
        },
        "pose_kinematics_range": {
            "knee_flex_L_deg": [round(min(ret_knee_deg["L"]), 1), round(max(ret_knee_deg["L"]), 1)],
            "knee_flex_R_deg": [round(min(ret_knee_deg["R"]), 1), round(max(ret_knee_deg["R"]), 1)],
            "araimandi_frames_L_80_118": araimandi_l,
            "araimandi_frames_R_80_118": araimandi_r,
            "elbow_flex_L_deg": [round(min(ret_elbow_deg["L"]), 1), round(max(ret_elbow_deg["L"]), 1)],
            "elbow_flex_R_deg": [round(min(ret_elbow_deg["R"]), 1), round(max(ret_elbow_deg["R"]), 1)],
            "shoulder_elev_L_deg": [round(min(ret_sh_elev_deg["L"]), 1), round(max(ret_sh_elev_deg["L"]), 1)],
            "shoulder_elev_R_deg": [round(min(ret_sh_elev_deg["R"]), 1), round(max(ret_sh_elev_deg["R"]), 1)],
        },
        "source_vs_retargeted_fidelity": {
            "pelvis_z_pearson_r": pelv_corr,
            "knee_flex_L_pearson_r": knee_corr_l,
            "knee_flex_R_pearson_r": knee_corr_r,
            "foot_lift_L_pearson_r": foot_corr_l,
            "foot_lift_R_pearson_r": foot_corr_r,
            "frontal_2d_chord_mean_err_deg": {k: round(float(np.mean(v)), 1) for k, v in orient_2d_err.items()},
            "monocular_3d_chord_mean_err_deg": {k: round(float(np.mean(v)), 1) for k, v in orient_3d_err.items()},
        },
        "rendered_sequences": rendered_views,
    }


def _render_clip_sequences(
    clip_id: str,
    scene: bpy.types.Scene,
    rig_obj: bpy.types.Object,
    frames: list[dict[str, Any]],
    pelv_arr: np.ndarray,
) -> list[dict[str, Any]]:
    """Render short continuous motion sequences across required views, encode MP4 + 6-tile strip."""
    _configure_render(samples=16, width=640, height=800)
    clip_dir = RENDER_BASE / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)

    # Pick expressive 36-frame (1.2s) transition window per clip
    n = len(frames)
    win_len = min(36, n)
    if clip_id == "01_nattadavu_araimandi":
        start_f = 5  # Captures Araimandi stance -> high knee Nattadavu step -> heel strike
        views = ("front", "side", "three_quarter", "closeup_feet", "closeup_knees", "closeup_shoulders_hands")
    elif clip_id == "02_kudithu_mettu":
        start_f = 20
        views = ("front", "three_quarter", "closeup_feet", "closeup_knees")
    elif clip_id == "03_thaiyathaihi_combined":
        start_f = 45
        views = ("front", "side", "three_quarter", "closeup_shoulders_hands")
    else:
        start_f = 30
        views = ("front", "three_quarter", "closeup_feet", "closeup_shoulders_hands")

    end_f = min(n, start_f + win_len)
    start_f = max(0, end_f - win_len)
    tx_mid = float(np.median(pelv_arr[start_f:end_f, 0]))
    hz_mid = float(np.median(pelv_arr[start_f:end_f, 2]))

    # Hide Rigify control widgets during review renders so pure anatomy/deformation is visible cleanly
    rig_was_hide = rig_obj.hide_render
    rig_obj.hide_render = True

    cam_specs = {
        "front": ((tx_mid, -3.55, 0.92), (tx_mid, 0.0, 0.85), 55.0),
        "side": ((tx_mid + 3.45, -0.05, 0.92), (tx_mid, 0.0, 0.85), 55.0),
        "three_quarter": ((tx_mid + 2.35, -2.55, 1.05), (tx_mid, 0.0, 0.85), 55.0),
        "closeup_feet": ((tx_mid + 0.30, -1.35, 0.28), (tx_mid, -0.04, 0.14), 56.0),
        "closeup_knees": ((tx_mid + 0.32, -1.55, 0.56), (tx_mid, -0.06, 0.46), 54.0),
        "closeup_shoulders_hands": ((tx_mid, -2.15, hz_mid + 0.44), (tx_mid, -0.12, hz_mid + 0.34), 38.0),
    }

    ffmpeg_exe = shutil.which("ffmpeg")
    rendered_info: list[dict[str, Any]] = []

    for vname in views:
        vdir = clip_dir / vname
        if vdir.exists():
            shutil.rmtree(vdir)
        vdir.mkdir(parents=True, exist_ok=True)
        cam_loc, tgt_loc, lens = cam_specs[vname]

        cam_data = bpy.data.cameras.new(f"Cam_{clip_id}_{vname}")
        cam_data.lens = lens
        cam_obj = bpy.data.objects.new(f"Cam_{clip_id}_{vname}", cam_data)
        scene.collection.objects.link(cam_obj)
        cam_obj.location = Vector(cam_loc)
        cam_obj.rotation_euler = (Vector(tgt_loc) - Vector(cam_loc)).to_track_quat("-Z", "Y").to_euler()
        scene.camera = cam_obj

        png_paths: list[str] = []
        for idx, f_idx in enumerate(range(start_f, end_f)):
            scene.frame_set(f_idx)
            out_png = vdir / f"frame_{idx:04d}.png"
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)
            png_paths.append(str(out_png.relative_to(ROOT)))

        bpy.data.objects.remove(cam_obj, do_unlink=True)
        bpy.data.cameras.remove(cam_data, do_unlink=True)

        mp4_path = clip_dir / f"{vname}_seq.mp4"
        strip_path = clip_dir / f"{vname}_strip.png"
        if ffmpeg_exe:
            subprocess.run(
                [ffmpeg_exe, "-y", "-framerate", "30", "-i", str(vdir / "frame_%04d.png"),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(mp4_path)],
                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            step_n = max(1, len(png_paths) // 6)
            subprocess.run(
                [ffmpeg_exe, "-y", "-i", str(vdir / "frame_%04d.png"),
                 "-vf", f"select=not(mod(n\\,{step_n})),scale=320:-1,tile=6x1",
                 "-frames:v", "1", str(strip_path)],
                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )

        rendered_info.append({
            "view": vname,
            "frame_window": [start_f, end_f - 1],
            "frame_count": len(png_paths),
            "mp4": str(mp4_path.relative_to(ROOT)) if mp4_path.is_file() else None,
            "strip_png": str(strip_path.relative_to(ROOT)) if strip_path.is_file() else None,
            "sample_pngs": [png_paths[0], png_paths[len(png_paths) // 2], png_paths[-1]] if png_paths else [],
        })

    rig_obj.hide_render = rig_was_hide
    return rendered_info


def main() -> None:
    _ensure_d_temp()
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", type=str, default=None)
    parser.add_argument("--skip-renders", action="store_true")
    args = parser.parse_args(argv)

    if args.clip:
        mocap_files = [MOCAP_DIR / f"{args.clip}.json"]
    else:
        mocap_files = sorted(MOCAP_DIR.glob("*.json"))

    results: dict[str, Any] = {}
    for mpath in mocap_files:
        mocap = json.loads(mpath.read_text(encoding="utf-8"))
        cid = mocap["clip_id"]
        bpath = EXP_DIR / f"phase4_retarget_{cid}.blend"
        if not bpath.is_file():
            raise FileNotFoundError(f"Retargeted blend not found: {bpath}")
        print(f"=== Validating {cid} ===")
        results[cid] = validate_clip(bpath, mpath, skip_renders=args.skip_renders)

    report = {
        "schema_version": "1.0",
        "phase": "Phase 4 Motion Capture Retargeting Prototype",
        "lbs_preserve_volume_disabled": True,
        "clips": results,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PHASE4_VALIDATION_COMPLETE:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

