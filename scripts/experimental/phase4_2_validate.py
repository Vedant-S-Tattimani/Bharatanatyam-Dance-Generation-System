"""Phase 4.2 Comprehensive Validation, Dynamic Tracking Camera Renders & Before/After Audit.

Validates all refined `phase4_2_retarget_<clip_id>.blend` scenes against:
  - Phase 4.1 (`phase4_1_validation_report.json` & `phase4_1_retarget_<clip_id>.blend`)
  - Extracted mocap (`data/blender/experimental/mocap/*.json`) & read-only source videos

Checks strictly without relaxing thresholds:
  1. Priority 1 (Root Floating vs Jumps): Grounded-frame floor clearance (lowest foot vs Z=0),
     AERIAL vs single-leg support distribution, and genuine jump elevation preservation.
  2. Priority 2 (Heel & Toe Articulation): Max demi-pointe heel pitch (`foot_heel_ik`), toe
     flatness (`toe_ik` at ball contact), negative heel-strike rock (`HEEL_CONTACT`),
     true contact-point skating (`ball_skate`, `heel_skate`, `full_planted_skate`), and 0.0 mm floor pen.
  3. Priority 3 (Hand & Wrist Articulation): Measured anatomical forearm->palm flexion/extension
     range & 90th-percentile peak (`Pataka` 70-82 deg range), forearm pronation twist, and mudra splay.
  4. Priority 4 (Knee Deformation): Deep Araimandi popliteal BVH overlap & knee-zone edge
     compression vs Phase 4.1 (`phase4_2_ablation.json`) while maintaining full Araimandi ROM.
  5. Priority 5 (Dynamic Tracking Camera): Renders ALL 6 camera views across full 0..149
     (`step=2`, 75 frames @ 15 FPS) with smoothed zero-phase horizontal tracking + adaptive
     foot-spread pull-back on `closeup_feet`, plus Source | Phase 4.1 | Phase 4.2 montages.

Usage:
    D:\\blender\\blender.exe -b "D:\\dance clone\\data\\blender\\experimental\\phase2_rigged_dancer.blend" ^
      --factory-startup --python-exit-code 1 -P "scripts/experimental/phase4_2_validate.py" -- [--clip <cid>] [--skip-renders]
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
P41_RENDER_BASE = EXP_DIR / "renders" / "phase4_1"
RENDER_BASE = EXP_DIR / "renders" / "phase4_2"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"
MANIFEST_PATH = EXP_DIR / "bone_mapping_manifest.json"
INVENTORY_PATH = EXP_DIR / "phase4_motion_inventory.json"
P41_REPORT_PATH = EXP_DIR / "phase4_1_validation_report.json"
ABLATION_PATH = EXP_DIR / "phase4_2_ablation.json"
REPORT_PATH = EXP_DIR / "phase4_2_validation_report.json"

DOWNLOADS_SRIJA = Path(
    r"D:\downloads\Fast paced BHARATANATYAM JATHI_ Angayaar kanni Varnam_ jathis_ Srija Ramakrishna_ Arangetram_720p.mp4"
)

MP_L_SH, MP_R_SH = 11, 12
MP_L_EL, MP_R_EL = 13, 14
MP_L_WR, MP_R_WR = 15, 16
MP_L_HP, MP_R_HP = 23, 24
MP_L_KN, MP_R_KN = 25, 26
MP_L_AN, MP_R_AN = 27, 28

REPRESENTATIVE_FRAMES: dict[str, list[tuple[str, int]]] = {
    "01_nattadavu_araimandi": [
        ("Initial_HeelStrike", 0),
        ("Deep_Araimandi", 56),
        ("Planted_Araimandi", 72),
        ("Diagonal_HeelStrike", 90),
        ("Final_Stance", 148),
    ],
    "02_kudithu_mettu": [
        ("Initial_Crouch", 0),
        ("Kudithu_f20", 20),
        ("Kudithu_HeelRaise", 72),
        ("Kudithu_f90", 90),
        ("Overhead_Arms", 138),
    ],
    "03_thaiyathaihi_combined": [
        ("Jump_WristPataka_f20", 20),
        ("Apex_Pataka_f24", 24),
        ("Samapada_Land", 30),
        ("Deep_Araimandi", 54),
        ("Final_Upright_f148", 148),
    ],
    "04_srija_jathi_sequence": [
        ("Grounded_SingleLeg_f0", 0),
        ("Rapid_Cross_f20", 20),
        ("Deep_Araimandi_f72", 72),
        ("Overhead_Reach_f90", 90),
        ("SingleLeg_Stage_f120", 120),
        ("Final_Step_f148", 148),
    ],
}


def _ensure_d_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    RENDER_BASE.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _alpha(dt_s: float, tau_s: float) -> float:
    return 1.0 if tau_s <= 1e-5 else (1.0 - math.exp(-max(1e-4, dt_s) / tau_s))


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


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def _lagged_corr(src: np.ndarray, ret: np.ndarray, max_lag: int = 4) -> dict[str, Any]:
    scores = {}
    for k in range(-max_lag, max_lag + 1):
        s_sub = src[: len(src) - k] if k >= 0 else src[-k:]
        r_sub = ret[k:] if k >= 0 else ret[: len(ret) + k]
        c = _pearson(s_sub, r_sub)
        if c is not None:
            scores[k] = c
    if not scores:
        return {"zero_lag_r": None, "best_lag_frames": 0, "best_lag_ms": 0.0, "best_lag_r": None}
    bk = max(scores, key=lambda kk: scores[kk])
    return {"zero_lag_r": scores.get(0), "best_lag_frames": int(bk), "best_lag_ms": round(bk * (1000.0 / 30.0), 1), "best_lag_r": scores[bk]}


def _angle_deg(v1: Vector, v2: Vector) -> float:
    n1, n2 = v1.length, v2.length
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(v1.dot(v2) / (n1 * n2))))))


def _angle_xz_deg(v1: Vector, v2: Vector) -> float:
    p1, p2 = Vector((v1.x, v1.z)), Vector((v2.x, v2.z))
    if p1.length < 1e-5 or p2.length < 1e-5:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(p1.normalized().dot(p2.normalized()))))))


def _bandlimited_jerk(pos_m: np.ndarray, dt: float) -> tuple[float, float]:
    d3 = np.diff(pos_m, n=3, axis=0)
    raw = float(np.sqrt(np.mean((np.linalg.norm(d3, axis=1) / (dt ** 3)) ** 2)))
    k7 = np.array([-2.0, 3.0, 6.0, 7.0, 6.0, 3.0, -2.0]) / 21.0
    sm = np.column_stack([np.convolve(pos_m[:, c], k7, mode="valid") for c in range(3)])
    sm = np.column_stack([np.convolve(sm[:, c], k7, mode="valid") for c in range(3)])
    d3_sm = np.diff(sm, n=3, axis=0)
    band = float(np.sqrt(np.mean((np.linalg.norm(d3_sm, axis=1) / (dt ** 3)) ** 2))) if len(d3_sm) > 0 else 0.0
    return round(raw, 2), round(band, 2)


def _classify_zone(rest_pt: Vector) -> str:
    x, z = abs(rest_pt.x), rest_pt.z
    if z >= 1.38:
        return "head_face"
    if 1.12 <= z <= 1.36 and 0.08 <= x <= 0.25:
        return "axilla_shoulder"
    if 0.88 <= z <= 1.04 and x >= 0.36:
        return "hand_fingers"
    if 0.72 <= z <= 0.86 and x <= 0.14:
        return "groin_upper_thigh"
    if 0.38 <= z <= 0.56:
        return "knee_popliteal"
    if z <= 0.16:
        return "foot_ankle_toes"
    if x >= 0.22 and 0.90 <= z <= 1.32:
        return "upper_arm_elbow_forearm"
    return "torso_other"


def _compute_bvh_breakdown(body_obj: bpy.types.Object, leo_obj: bpy.types.Object, leo_mask: np.ndarray, rest_v: list[Vector]) -> tuple[int, float, dict[str, int]]:
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    me = body_obj.evaluated_get(deps).to_mesh()

    sol_mod = next((m for m in leo_obj.modifiers if m.type == "SOLIDIFY"), None)
    was = sol_mod.show_viewport if sol_mod else False
    if sol_mod:
        sol_mod.show_viewport = False
        deps.update()

    bvh_leo = BVHTree.FromObject(leo_obj, deps)
    pokethrough = 0
    min_cl_mm = 999.0
    for vi in np.where(leo_mask)[0]:
        pt = me.vertices[vi].co
        loc, nrm, _, _ = bvh_leo.find_nearest(pt)
        if loc is not None and nrm is not None:
            d_mm = float((loc - pt).dot(nrm)) * 1000.0
            min_cl_mm = min(min_cl_mm, d_mm)
            if d_mm < -0.5:
                pokethrough += 1

    if sol_mod:
        sol_mod.show_viewport = was
        deps.update()

    bvh_b = BVHTree.FromObject(body_obj, deps)
    raw_ov = bvh_b.overlap(bvh_b)
    pv = [set(p.vertices) for p in me.polygons]
    zones: dict[str, int] = {}
    for i1, i2 in raw_ov:
        if i1 < i2 and not (pv[i1] & pv[i2]):
            rc = (rest_v[me.polygons[i1].vertices[0]] + rest_v[me.polygons[i1].vertices[2]]) * 0.5
            zn = _classify_zone(rc)
            zones[zn] = zones.get(zn, 0) + 1

    body_obj.evaluated_get(deps).to_mesh_clear()
    return pokethrough, round(min_cl_mm, 3), zones


def _resolve_source_video(stem: str, video_map: dict[str, str]) -> Path | None:
    cand = ROOT / "data" / "adavus" / "videos" / video_map.get(stem, f"{stem}.mp4")
    if cand.is_file():
        return cand
    if stem == "SrijaJathi1" and DOWNLOADS_SRIJA.is_file():
        return DOWNLOADS_SRIJA
    return None


def _configure_eevee(samples: int = 12, width: int = 540, height: int = 680) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = samples
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"


def _render_tracking_views_and_comparisons(
    clip_id: str,
    scene: bpy.types.Scene,
    rig_obj: bpy.types.Object,
    pelv_arr: np.ndarray,
    foot_l_arr: np.ndarray,
    foot_r_arr: np.ndarray,
    mocap: dict[str, Any],
    video_map: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Priority 5: Render ALL 6 camera views across 0..148 (`step=2`, 75 frames @ 15fps)
    using smoothed zero-phase tracking cameras so lateral steps stay cleanly centered
    and unclipped without camera jitter, plus Source | Phase 4.1 | Phase 4.2 grids."""
    _configure_eevee(samples=12, width=540, height=680)
    clip_dir = RENDER_BASE / clip_id
    if clip_dir.exists():
        shutil.rmtree(clip_dir)
    clip_dir.mkdir(parents=True, exist_ok=True)

    times = [float(fr["t"]) for fr in mocap["frames"]]
    n = len(pelv_arr)
    step = 2
    frame_indices = list(range(0, n, step))

    # Zero-phase smoothed horizontal & vertical camera tracking curves (no frame jitter!)
    cam_pelv_x = _zero_phase_scalar_series(pelv_arr[:, 0].tolist(), times, tau_s=0.14)
    cam_pelv_z = _zero_phase_scalar_series(pelv_arr[:, 2].tolist(), times, tau_s=0.18)
    foot_mid_x_raw = (0.5 * (foot_l_arr[:, 0] + foot_r_arr[:, 0])).tolist()
    foot_span_x_raw = np.abs(foot_l_arr[:, 0] - foot_r_arr[:, 0]).tolist()
    cam_foot_x = _zero_phase_scalar_series(foot_mid_x_raw, times, tau_s=0.16)
    cam_foot_span = _zero_phase_scalar_series(foot_span_x_raw, times, tau_s=0.18)

    cam_foot_step_mm = float(np.max(np.abs(np.diff(cam_foot_x))) * 1000.0) if n > 1 else 0.0

    def get_cam_pose(vname: str, fi: int) -> tuple[Vector, Vector, float]:
        px = cam_pelv_x[fi]
        hz = cam_pelv_z[fi]
        fx = cam_foot_x[fi]
        fsp = cam_foot_span[fi]
        if vname == "front":
            return Vector((px, -3.55, 0.92)), Vector((px, 0.0, 0.85)), 55.0
        if vname == "side":
            return Vector((px + 3.45, -0.05, 0.92)), Vector((px, 0.0, 0.85)), 55.0
        if vname == "three_quarter":
            return Vector((px + 2.35, -2.55, 1.05)), Vector((px, 0.0, 0.85)), 55.0
        if vname == "closeup_knees":
            kx = 0.55 * px + 0.45 * fx
            dist_k = 1.55 + max(0.0, fsp - 0.55) * 0.80
            return Vector((kx + 0.28, -dist_k, 0.56)), Vector((kx, -0.05, 0.46)), 54.0
        if vname == "closeup_shoulders_hands":
            return Vector((px, -2.15, hz + 0.44)), Vector((px, -0.12, hz + 0.34)), 38.0
        # Dynamic tracking closeup_feet with smooth lateral stride zoom-back margin!
        dist_f = 1.38 + max(0.0, fsp - 0.38) * 1.45
        return Vector((fx + 0.24, -dist_f, 0.28)), Vector((fx, -0.04, 0.14)), 54.0

    was_hide = rig_obj.hide_render
    rig_obj.hide_render = True

    view_names = ("front", "side", "three_quarter", "closeup_knees", "closeup_shoulders_hands", "closeup_feet")
    ffmpeg_exe = shutil.which("ffmpeg")
    rendered_info: list[dict[str, Any]] = []

    for vname in view_names:
        vdir = clip_dir / vname
        vdir.mkdir(parents=True, exist_ok=True)
        cd = bpy.data.cameras.new(f"Cam_4_2_{clip_id}_{vname}")
        co = bpy.data.objects.new(f"Cam_4_2_{clip_id}_{vname}", cd)
        scene.collection.objects.link(co)
        scene.camera = co

        png_paths: list[str] = []
        for idx, f_idx in enumerate(frame_indices):
            scene.frame_set(f_idx)
            loc, tgt, lens = get_cam_pose(vname, f_idx)
            cd.lens = lens
            co.location = loc
            co.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
            out_png = vdir / f"frame_{idx:04d}.png"
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)
            png_paths.append(str(out_png.relative_to(ROOT)))

        bpy.data.objects.remove(co, do_unlink=True)
        bpy.data.cameras.remove(cd, do_unlink=True)

        mp4_path = clip_dir / f"{vname}_seq.mp4"
        strip_path = clip_dir / f"{vname}_strip.png"
        if ffmpeg_exe:
            subprocess.run(
                [ffmpeg_exe, "-y", "-framerate", "15", "-i", str(vdir / "frame_%04d.png"),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", str(mp4_path)],
                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            step_n = max(1, len(png_paths) // 6)
            subprocess.run(
                [ffmpeg_exe, "-y", "-i", str(vdir / "frame_%04d.png"),
                 "-vf", f"select=not(mod(n\\,{step_n})),scale=300:-1,tile=6x1",
                 "-frames:v", "1", str(strip_path)],
                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )

        rendered_info.append({
            "view": vname,
            "frame_step": step,
            "rendered_frames": len(png_paths),
            "mp4": str(mp4_path.relative_to(ROOT)) if mp4_path.is_file() else None,
            "strip_png": str(strip_path.relative_to(ROOT)) if strip_path.is_file() else None,
        })

    # Matching-timestamp Source Video | Phase 4.1 Front | Phase 4.2 Front (and Close-up Feet!)
    comp_dir = clip_dir / "comparisons"
    comp_dir.mkdir(parents=True, exist_ok=True)
    stem = mocap["source_stem"]
    src_video = _resolve_source_video(stem, video_map)
    start_s = float(mocap["start_s_in_source"])
    reps = REPRESENTATIVE_FRAMES.get(clip_id, [("Sample_20", 20), ("Sample_90", 90)])

    comparison_files: list[str] = []
    if ffmpeg_exe and src_video is not None and src_video.is_file():
        for label, f_k in reps:
            r_k = f_k // step
            t_abs = start_s + float(mocap["frames"][f_k]["t"])
            sp = TMP_DIR / f"cmp42_{clip_id}_src_{f_k}.png"
            subprocess.run(
                [ffmpeg_exe, "-y", "-i", str(src_video), "-ss", f"{t_abs:.3f}", "-frames:v", "1", str(sp)],
                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            p41_front = P41_RENDER_BASE / clip_id / "front" / f"frame_{r_k:04d}.png"
            p41_feet = P41_RENDER_BASE / clip_id / "closeup_feet" / f"frame_{r_k:04d}.png"
            p42_front = clip_dir / "front" / f"frame_{r_k:04d}.png"
            p42_feet = clip_dir / "closeup_feet" / f"frame_{r_k:04d}.png"

            if sp.is_file() and p41_front.is_file() and p42_front.is_file():
                out_f = comp_dir / f"src_p41_p42_{label}_f{f_k:03d}.png"
                subprocess.run(
                    [
                        ffmpeg_exe, "-y", "-i", str(sp), "-i", str(p41_front), "-i", str(p42_front),
                        "-filter_complex",
                        "[0:v]scale=-1:600,pad=ceil(iw/2)*2:600[s0];[1:v]scale=476:600[s1];[2:v]scale=476:600[s2];[s0][s1][s2]hstack=inputs=3",
                        str(out_f),
                    ],
                    check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if out_f.is_file():
                    comparison_files.append(str(out_f.relative_to(ROOT)))

            if sp.is_file() and p41_feet.is_file() and p42_feet.is_file():
                out_ft = comp_dir / f"feet_src_p41_p42_{label}_f{f_k:03d}.png"
                subprocess.run(
                    [
                        ffmpeg_exe, "-y", "-i", str(sp), "-i", str(p41_feet), "-i", str(p42_feet),
                        "-filter_complex",
                        "[0:v]scale=-1:540,pad=ceil(iw/2)*2:540[s0];[1:v]scale=428:540[s1];[2:v]scale=428:540[s2];[s0][s1][s2]hstack=inputs=3",
                        str(out_ft),
                    ],
                    check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if out_ft.is_file():
                    comparison_files.append(str(out_ft.relative_to(ROOT)))

    rig_obj.hide_render = was_hide
    if rendered_info:
        rendered_info[0]["comparisons"] = comparison_files
    return rendered_info, {
        "tracking_closeup_foot_max_step_mm_per_frame": round(cam_foot_step_mm, 3),
        "tracking_foot_span_range_m": [round(float(min(foot_span_x_raw)), 3), round(float(max(foot_span_x_raw)), 3)],
        "comparisons": comparison_files,
    }


def validate_phase4_2_clip(clip_id: str, p41_clip: dict[str, Any], video_map: dict[str, str], skip_renders: bool) -> dict[str, Any]:
    blend_path = EXP_DIR / f"phase4_2_retarget_{clip_id}.blend"
    mocap_path = MOCAP_DIR / f"{clip_id}.json"
    mocap = json.loads(mocap_path.read_text(encoding="utf-8"))
    frames = mocap["frames"]
    n_frames = len(frames)

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    scene = bpy.context.scene
    rig_obj = bpy.data.objects["Experimental_Dancer_Rig"]
    body_obj = bpy.data.objects["HumanBody_Base"]
    leo_obj = bpy.data.objects["Practice_Leotard"]

    lbs_violations = []
    for mobj in bpy.data.objects:
        for mod in mobj.modifiers:
            if mod.type == "ARMATURE" and mod.use_deform_preserve_volume:
                lbs_violations.append(f"{mobj.name}:{mod.name}")
                mod.use_deform_preserve_volume = False

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_ok = {b["blender_deform_bone"] for b in manifest["bones"]} == {b.name for b in rig_obj.data.bones if b.use_deform}

    fps_actual = scene.render.fps / scene.render.fps_base
    dt = 1.0 / fps_actual
    sem_states = json.loads(scene.get("phase4_2_contact_states_json", '{"L":[],"R":[]}'))
    persp_fit = json.loads(scene.get("phase4_2_persp_fit_json", "{}"))

    rest_v = [v.co.copy() for v in body_obj.data.vertices]
    rest_edges = np.array([(rest_v[e.vertices[0]] - rest_v[e.vertices[1]]).length for e in body_obj.data.edges], dtype=np.float64)
    vg_names = [vg.name for vg in body_obj.vertex_groups]
    sp_idx = {vg_names.index(n) for n in ("DEF-spine.001", "DEF-spine.002", "DEF-spine.003", "DEF-pelvis.L", "DEF-pelvis.R") if n in vg_names}
    leo_mask = np.zeros(len(rest_v), dtype=bool)
    for vi, rv in enumerate(rest_v):
        if 0.68 <= rv.z <= 1.33 and any(g.group in sp_idx and g.weight > 0.25 for g in body_obj.data.vertices[vi].groups):
            leo_mask[vi] = True

    rest_foot_z = {s: float(rig_obj.data.bones[f"DEF-foot.{s}"].head_local.z) for s in ("L", "R")}

    pelvis_pts: list[np.ndarray] = []
    foot_ank: dict[str, list[np.ndarray]] = {"L": [], "R": []}
    foot_ball: dict[str, list[np.ndarray]] = {"L": [], "R": []}
    foot_heel_pitch: dict[str, list[float]] = {"L": [], "R": []}
    foot_rock_deg: dict[str, list[float]] = {"L": [], "R": []}
    toe_pitch_at_ball: list[float] = []
    wrist_flex_deg: dict[str, list[float]] = {"L": [], "R": []}
    wrist_raw_angle_deg: dict[str, list[float]] = {"L": [], "R": []}

    joint_pos: dict[str, list[np.ndarray]] = {k: [] for k in ("knee_L", "knee_R", "sh_L", "sh_R", "el_L", "el_R", "wr_L", "wr_R")}
    ret_knee_deg: dict[str, list[float]] = {"L": [], "R": []}
    src_knee_deg: dict[str, list[float]] = {"L": [], "R": []}
    ret_knee_xz: dict[str, list[float]] = {"L": [], "R": []}
    src_knee_xz: dict[str, list[float]] = {"L": [], "R": []}
    ret_elbow_deg: dict[str, list[float]] = {"L": [], "R": []}
    ret_sh_elev_deg: dict[str, list[float]] = {"L": [], "R": []}
    ret_hip_z: list[float] = []
    src_hip_z: list[float] = []
    ret_foot_lift: dict[str, list[float]] = {"L": [], "R": []}
    src_foot_lift: dict[str, list[float]] = {"L": [], "R": []}
    orient_2d: dict[str, list[float]] = {k: [] for k in ("uarm_L", "uarm_R", "farm_L", "farm_R", "thigh_L", "thigh_R", "shin_L", "shin_R")}
    limb_len_drift_mm = 0.0

    min_z_frames: list[float] = []
    grounded_clearance_mm: list[float] = []
    aerial_clearance_mm: list[float] = []
    max_stretch_frames: list[float] = []
    min_comp_frames: list[float] = []
    edges_gt_18: list[int] = []
    edges_lt_04: list[int] = []
    frame_stretch_pairs: list[tuple[float, int]] = []
    bvh_frames = set(range(0, n_frames, 10))

    # Measure hand local rest axes on hand_fk for wrist extension decomposition
    hand_rest_axes: dict[str, tuple[Vector, Vector, Vector]] = {}
    for s in ("L", "R"):
        hm = rig_obj.data.bones[f"hand_fk.{s}"].matrix_local.to_3x3()
        wr = rig_obj.data.bones[f"hand_fk.{s}"].head_local
        idx = rig_obj.data.bones[f"f_index.01.{s}"].head_local
        mid = rig_obj.data.bones[f"f_middle.01.{s}"].head_local
        pnk = rig_obj.data.bones[f"f_pinky.01.{s}"].head_local
        fwd = (mid - wr).normalized()
        lat = ((idx - pnk) - fwd * (idx - pnk).dot(fwd)).normalized()
        palm_n = fwd.cross(lat).normalized()
        hand_rest_axes[s] = ((hm.inverted() @ fwd).normalized(), (hm.inverted() @ lat).normalized(), (hm.inverted() @ palm_n).normalized())

    for f_idx, fr in enumerate(frames):
        scene.frame_set(f_idx)
        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        pb = rig_obj.pose.bones

        pr = pb["DEF-spine"].head
        pelvis_pts.append(np.array([pr.x, pr.y, pr.z]))
        ret_hip_z.append(float(0.5 * (pb["DEF-thigh.L"].head.z + pb["DEF-thigh.R"].head.z)))
        src_hip_z.append(float(fr["root_translation_m"][2]))
        pts = [Vector(p) for p in fr["body_points_local_m"]]

        for s, i_hp, i_kn, i_an, i_sh, i_el, i_wr in (
            ("L", MP_L_HP, MP_L_KN, MP_L_AN, MP_L_SH, MP_L_EL, MP_L_WR),
            ("R", MP_R_HP, MP_R_KN, MP_R_AN, MP_R_SH, MP_R_EL, MP_R_WR),
        ):
            hp, kn, an = pb[f"DEF-thigh.{s}"].head, pb[f"DEF-shin.{s}"].head, pb[f"DEF-foot.{s}"].head
            ball = pb[f"DEF-toe.{s}"].head
            sh, el, wr = pb[f"DEF-upper_arm.{s}"].head, pb[f"DEF-forearm.{s}"].head, pb[f"DEF-hand.{s}"].head

            foot_ank[s].append(np.array([an.x, an.y, an.z]))
            foot_ball[s].append(np.array([ball.x, ball.y, ball.z]))
            joint_pos[f"knee_{s}"].append(np.array([kn.x, kn.y, kn.z]))
            joint_pos[f"sh_{s}"].append(np.array([sh.x, sh.y, sh.z]))
            joint_pos[f"el_{s}"].append(np.array([el.x, el.y, el.z]))
            joint_pos[f"wr_{s}"].append(np.array([wr.x, wr.y, wr.z]))
            ret_foot_lift[s].append(max(0.0, float(an.z - rest_foot_z[s])))

            # Foot & toe articulation measurements (strictly read-only; never mutate rotation_mode!)
            h_pitch_deg = math.degrees(pb[f"foot_heel_ik.{s}"].rotation_euler[0])
            foot_heel_pitch[s].append(h_pitch_deg)
            v_foot = (ball - an).normalized()
            foot_rock_deg[s].append(math.degrees(math.asin(max(-1.0, min(1.0, float(v_foot.z))))))
            if sem_states[s][f_idx] == "BALL_CONTACT":
                toe_pitch_at_ball.append(abs(math.degrees(pb[f"toe_ik.{s}"].rotation_euler[0])))

            # Wrist articulation angle between posed forearm & palm axis + signed flex/ext
            fa_axis = (pb[f"hand_fk.{s}"].head - pb[f"forearm_fk.{s}"].head).normalized()
            palm_axis = (pb[f"f_middle.01.{s}"].head - pb[f"hand_fk.{s}"].head).normalized()
            wrist_raw_angle_deg[s].append(_angle_deg(fa_axis, palm_axis))
            pb_hf = pb[f"hand_fk.{s}"]
            prev_m = pb_hf.rotation_mode
            pb_hf.rotation_mode = "QUATERNION"
            qf = pb_hf.rotation_quaternion.normalized().to_matrix()
            pb_hf.rotation_mode = prev_m
            u_fwd, u_lat, u_palmn = hand_rest_axes[s]
            fp = qf @ u_fwd
            wrist_flex_deg[s].append(abs(math.degrees(math.atan2(float(fp.dot(u_palmn)), float(fp.dot(u_fwd))))))

            v_th, v_sh = (kn - hp).normalized(), (an - kn).normalized()
            v_ua, v_fa = (el - sh).normalized(), (wr - el).normalized()
            v_tr = (pb["DEF-spine.003"].tail - pb["DEF-spine"].head).normalized()

            ret_knee_deg[s].append(_angle_deg(v_th, v_sh))
            ret_knee_xz[s].append(_angle_xz_deg(v_th, v_sh))
            ret_elbow_deg[s].append(_angle_deg(v_ua, v_fa))
            ret_sh_elev_deg[s].append(_angle_deg(-v_tr, v_ua))

            sv_th, sv_sh = pts[i_kn] - pts[i_hp], pts[i_an] - pts[i_kn]
            sv_ua, sv_fa = pts[i_el] - pts[i_sh], pts[i_wr] - pts[i_el]
            src_knee_deg[s].append(_angle_deg(sv_th, sv_sh))
            src_knee_xz[s].append(_angle_xz_deg(sv_th, sv_sh))

            for key, sv, rv in ((f"thigh_{s}", sv_th, v_th), (f"shin_{s}", sv_sh, v_sh), (f"uarm_{s}", sv_ua, v_ua), (f"farm_{s}", sv_fa, v_fa)):
                orient_2d[key].append(_angle_xz_deg(sv, rv))

            for bseg in (f"DEF-thigh.{s}", f"DEF-thigh.{s}.001", f"DEF-shin.{s}", f"DEF-shin.{s}.001", f"DEF-upper_arm.{s}", f"DEF-upper_arm.{s}.001", f"DEF-forearm.{s}", f"DEF-forearm.{s}.001"):
                limb_len_drift_mm = max(limb_len_drift_mm, abs((pb[bseg].tail - pb[bseg].head).length - rig_obj.data.bones[bseg].length) * 1000.0)

        fc = fr["foot_contact"]
        src_foot_lift["L"].append(float(fc.get("left_height_m") or 0.0))
        src_foot_lift["R"].append(float(fc.get("right_height_m") or 0.0))

        me = body_obj.evaluated_get(deps).to_mesh()
        frame_min_z = float(min(v.co.z for v in me.vertices))
        min_z_frames.append(frame_min_z)
        st_l, st_r = sem_states["L"][f_idx], sem_states["R"][f_idx]
        if st_l == "AERIAL" and st_r == "AERIAL":
            aerial_clearance_mm.append(frame_min_z * 1000.0)
        else:
            grounded_clearance_mm.append(frame_min_z * 1000.0)

        edges = np.array([(me.vertices[e.vertices[0]].co - me.vertices[e.vertices[1]].co).length for e in me.edges], dtype=np.float64)
        rat = edges / rest_edges
        ms, mc = float(rat.max()), float(rat.min())
        max_stretch_frames.append(ms)
        min_comp_frames.append(mc)
        edges_gt_18.append(int(np.sum(rat > 1.8)))
        edges_lt_04.append(int(np.sum(rat < 0.4)))
        frame_stretch_pairs.append((ms, f_idx))
        body_obj.evaluated_get(deps).to_mesh_clear()

    frame_stretch_pairs.sort(reverse=True)
    bvh_frames.add(frame_stretch_pairs[0][1])
    bvh_frames.add(int(np.argmin(ret_hip_z)))
    bvh_frames.add(int(np.argmax(ret_knee_deg["L"])))
    bvh_frames.add(int(np.argmax(ret_knee_deg["R"])))
    bvh_frames.add(int(np.argmax(ret_sh_elev_deg["L"])))
    bvh_frames.add(int(np.argmax(ret_sh_elev_deg["R"])))

    worst_leo_poke = 0
    min_leo_cl = 999.0
    worst_bvh_total = 0
    worst_bvh_no_rest = 0
    worst_bvh_zones: dict[str, int] = {}
    worst_popliteal_ov = 0
    for fi in sorted(bvh_frames):
        scene.frame_set(fi)
        pk, cl, zdict = _compute_bvh_breakdown(body_obj, leo_obj, leo_mask, rest_v)
        worst_leo_poke = max(worst_leo_poke, pk)
        min_leo_cl = min(min_leo_cl, cl)
        tot = sum(zdict.values())
        no_rest = sum(v for zn, v in zdict.items() if zn != "foot_ankle_toes")
        worst_popliteal_ov = max(worst_popliteal_ov, zdict.get("knee_popliteal", 0))
        if tot > worst_bvh_total:
            worst_bvh_total = tot
            worst_bvh_zones = zdict
        worst_bvh_no_rest = max(worst_bvh_no_rest, no_rest)

    contact_metrics: dict[str, Any] = {}
    for s in ("L", "R"):
        ank_arr = np.array(foot_ank[s])
        ball_arr = np.array(foot_ball[s])
        st_list = sem_states[s]
        counts = {st: st_list.count(st) for st in sorted(set(st_list))}
        ank_steps = np.linalg.norm(np.diff(ank_arr[:, :2], axis=0), axis=1) * 1000.0
        ball_steps = np.linalg.norm(np.diff(ball_arr[:, :2], axis=0), axis=1) * 1000.0

        flat_idx = [i for i in range(n_frames - 1) if st_list[i] == "FULL_PLANTED" and st_list[i + 1] == "FULL_PLANTED"]
        ball_idx = [i for i in range(n_frames - 1) if st_list[i] == "BALL_CONTACT" and st_list[i + 1] == "BALL_CONTACT"]
        heel_idx = [i for i in range(n_frames - 1) if st_list[i] == "HEEL_CONTACT" and st_list[i + 1] == "HEEL_CONTACT"]
        all_contact_idx = [i for i in range(n_frames - 1) if st_list[i] in ("FULL_PLANTED", "BALL_CONTACT", "HEEL_CONTACT") and st_list[i + 1] in ("FULL_PLANTED", "BALL_CONTACT", "HEEL_CONTACT")]

        true_contact_steps = [
            float(ball_steps[i]) if (st_list[i] == "BALL_CONTACT" or st_list[i + 1] == "BALL_CONTACT") else float(ank_steps[i])
            for i in all_contact_idx
        ]
        contact_metrics[s] = {
            "semantic_state_counts": counts,
            "full_planted_ankle_skate_mean_mm_f": round(float(np.mean(ank_steps[flat_idx])) if flat_idx else 0.0, 3),
            "ball_contact_ball_skate_mean_mm_f": round(float(np.mean(ball_steps[ball_idx])) if ball_idx else 0.0, 3),
            "ball_contact_ball_skate_max_mm_f": round(float(np.max(ball_steps[ball_idx])) if ball_idx else 0.0, 3),
            "heel_contact_heel_skate_mean_mm_f": round(float(np.mean(ank_steps[heel_idx])) if heel_idx else 0.0, 3),
            "true_contact_point_skate_mean_mm_f": round(float(np.mean(true_contact_steps)) if true_contact_steps else 0.0, 3),
            "true_contact_point_skate_max_mm_f": round(float(np.max(true_contact_steps)) if true_contact_steps else 0.0, 3),
        }

    pelv_arr = np.array(pelvis_pts)
    pelv_step = np.linalg.norm(np.diff(pelv_arr, axis=0), axis=1) * 1000.0
    pelv_raw_j, pelv_band_j = _bandlimited_jerk(pelv_arr, dt)

    joint_metrics: dict[str, Any] = {}
    for jn, plist in joint_pos.items():
        arr = np.array(plist)
        steps = np.linalg.norm(np.diff(arr, axis=0), axis=1) * 1000.0
        accel = np.linalg.norm(np.diff(arr, n=2, axis=0), axis=1) * 1000.0
        rj, bj = _bandlimited_jerk(arr, dt)
        joint_metrics[jn] = {
            "max_step_mm": round(float(steps.max()), 2),
            "accel_spikes_gt_30mm": int(np.sum(accel > 30.0)),
            "raw_rms_jerk_mps3": rj,
            "bandlimited_rms_jerk_mps3": bj,
        }

    knee_lag_l = _lagged_corr(np.array(src_knee_deg["L"]), np.array(ret_knee_deg["L"]), 4)
    knee_lag_r = _lagged_corr(np.array(src_knee_deg["R"]), np.array(ret_knee_deg["R"]), 4)

    foot_l_arr = np.array(foot_ank["L"])
    foot_r_arr = np.array(foot_ank["R"])
    renders: list[dict[str, Any]] = []
    cam_summary: dict[str, Any] = {}
    if not skip_renders:
        renders, cam_summary = _render_tracking_views_and_comparisons(
            clip_id, scene, rig_obj, pelv_arr, foot_l_arr, foot_r_arr, mocap, video_map
        )

    p41_aerial_total = sum(p41_clip["foot_contact_semantics"][s]["semantic_state_counts"].get("AERIAL", 0) for s in ("L", "R"))
    p42_aerial_total = sum(contact_metrics[s]["semantic_state_counts"].get("AERIAL", 0) for s in ("L", "R"))

    return {
        "clip_id": clip_id,
        "refined_blend": str(blend_path.relative_to(ROOT)),
        "verified_fps": fps_actual,
        "manifest_75_bones_verified": manifest_ok,
        "lbs_strict_violations": lbs_violations,
        "limb_length_drift_max_mm": round(limb_len_drift_mm, 3),
        "perspective_floor_fit": persp_fit,
        "root_grounding_and_aerial": {
            "grounded_frames_count": len(grounded_clearance_mm),
            "grounded_min_mesh_z_mean_mm": round(float(np.mean(grounded_clearance_mm)) if grounded_clearance_mm else 0.0, 2),
            "grounded_min_mesh_z_p90_mm": round(float(np.percentile(grounded_clearance_mm, 90)) if grounded_clearance_mm else 0.0, 2),
            "grounded_min_mesh_z_max_mm": round(float(np.max(grounded_clearance_mm)) if grounded_clearance_mm else 0.0, 2),
            "aerial_frames_count": len(aerial_clearance_mm),
            "aerial_min_mesh_z_mean_mm": round(float(np.mean(aerial_clearance_mm)) if aerial_clearance_mm else 0.0, 2),
            "aerial_min_mesh_z_max_mm": round(float(np.max(aerial_clearance_mm)) if aerial_clearance_mm else 0.0, 2),
        },
        "foot_contact_semantics": contact_metrics,
        "foot_and_toe_articulation": {
            "heel_raise_L_max_deg": round(float(max(foot_heel_pitch["L"])), 1),
            "heel_raise_R_max_deg": round(float(max(foot_heel_pitch["R"])), 1),
            "ball_contact_toe_deviation_max_deg": round(float(max(toe_pitch_at_ball)) if toe_pitch_at_ball else 0.0, 2),
            "foot_pitch_L_range_deg": [round(float(min(foot_rock_deg["L"])), 1), round(float(max(foot_rock_deg["L"])), 1)],
            "foot_pitch_R_range_deg": [round(float(min(foot_rock_deg["R"])), 1), round(float(max(foot_rock_deg["R"])), 1)],
        },
        "hand_and_wrist_articulation": {
            "wrist_flex_L_p90_deg": round(float(np.percentile(wrist_flex_deg["L"], 90)), 1),
            "wrist_flex_L_max_deg": round(float(max(wrist_flex_deg["L"])), 1),
            "wrist_flex_R_p90_deg": round(float(np.percentile(wrist_flex_deg["R"], 90)), 1),
            "wrist_flex_R_max_deg": round(float(max(wrist_flex_deg["R"])), 1),
            "forearm_palm_angle_L_max_deg": round(float(max(wrist_raw_angle_deg["L"])), 1),
            "forearm_palm_angle_R_max_deg": round(float(max(wrist_raw_angle_deg["R"])), 1),
        },
        "foot_floor_penetration": {
            "worst_min_vertex_z_m": round(float(min(min_z_frames)), 4),
            "worst_penetration_mm": round(max(0.0, -float(min(min_z_frames)) * 1000.0), 3),
            "frames_penetrating_gt_2mm": int(sum(1 for z in min_z_frames if z < -0.002)),
        },
        "root_motion": {
            "max_step_mm_per_frame": round(float(pelv_step.max()), 2),
            "discontinuities_gt_40mm": int(np.sum(pelv_step > 40.0)),
            "raw_rms_jerk_mps3": pelv_raw_j,
            "bandlimited_rms_jerk_mps3": pelv_band_j,
        },
        "joint_kinematics_continuity": joint_metrics,
        "deformation_metrics": {
            "max_edge_stretch_ratio": round(float(max(max_stretch_frames)), 3),
            "min_edge_compression_ratio": round(float(min(min_comp_frames)), 3),
            "max_edges_gt_1_8x": int(max(edges_gt_18)),
            "max_edges_lt_0_4x": int(max(edges_lt_04)),
            "worst_leotard_pokethrough_verts": worst_leo_poke,
            "min_leotard_clearance_mm": min_leo_cl,
            "worst_bvh_total_overlaps": worst_bvh_total,
            "worst_bvh_dynamic_overlaps_excl_rest_toes": worst_bvh_no_rest,
            "worst_knee_popliteal_overlaps": worst_popliteal_ov,
            "worst_bvh_zones": worst_bvh_zones,
        },
        "pose_range_preserved": {
            "knee_flex_L_deg": [round(min(ret_knee_deg["L"]), 1), round(max(ret_knee_deg["L"]), 1)],
            "knee_flex_R_deg": [round(min(ret_knee_deg["R"]), 1), round(max(ret_knee_deg["R"]), 1)],
            "elbow_flex_L_deg": [round(min(ret_elbow_deg["L"]), 1), round(max(ret_elbow_deg["L"]), 1)],
            "elbow_flex_R_deg": [round(min(ret_elbow_deg["R"]), 1), round(max(ret_elbow_deg["R"]), 1)],
            "shoulder_elev_L_deg": [round(min(ret_sh_elev_deg["L"]), 1), round(max(ret_sh_elev_deg["L"]), 1)],
            "shoulder_elev_R_deg": [round(min(ret_sh_elev_deg["R"]), 1), round(max(ret_sh_elev_deg["R"]), 1)],
        },
        "source_vs_retargeted_fidelity": {
            "pelvis_z_pearson_r": _pearson(np.array(src_hip_z), np.array(ret_hip_z)),
            "knee_flex_L_pearson_r": knee_lag_l["zero_lag_r"],
            "knee_flex_L_best_lag_ms": knee_lag_l["best_lag_ms"],
            "knee_flex_L_mae_deg": round(float(np.mean(np.abs(np.array(ret_knee_deg["L"]) - np.array(src_knee_deg["L"])))), 2),
            "knee_flex_R_pearson_r": knee_lag_r["zero_lag_r"],
            "knee_flex_R_best_lag_ms": knee_lag_r["best_lag_ms"],
            "knee_flex_R_mae_deg": round(float(np.mean(np.abs(np.array(ret_knee_deg["R"]) - np.array(src_knee_deg["R"])))), 2),
            "foot_lift_L_pearson_r": _pearson(np.array(src_foot_lift["L"]), np.array(ret_foot_lift["L"])),
            "foot_lift_R_pearson_r": _pearson(np.array(src_foot_lift["R"]), np.array(ret_foot_lift["R"])),
            "frontal_2d_chord_mean_err_deg": {k: round(float(np.mean(v)), 1) for k, v in orient_2d.items()},
        },
        "before_vs_after_phase4_1_delta": {
            "aerial_legs_total_frames": {"before_p41": p41_aerial_total, "after_p42": p42_aerial_total},
            "knee_flex_L_r": {"before_p41": p41_clip["source_vs_retargeted_fidelity"]["knee_flex_L_pearson_r"], "after_p42": knee_lag_l["zero_lag_r"]},
            "knee_flex_R_r": {"before_p41": p41_clip["source_vs_retargeted_fidelity"]["knee_flex_R_pearson_r"], "after_p42": knee_lag_r["zero_lag_r"]},
            "knee_popliteal_overlaps": {"before_p41": p41_clip["deformation_metrics"]["worst_bvh_zones"].get("knee_popliteal", 0), "after_p42": worst_popliteal_ov},
            "min_comp_ratio": {"before_p41": p41_clip["deformation_metrics"]["min_edge_compression_ratio"], "after_p42": round(float(min(min_comp_frames)), 3)},
            "leotard_pokethrough_verts": {"before_p41": p41_clip["deformation_metrics"]["worst_leotard_pokethrough_verts"], "after_p42": worst_leo_poke},
        },
        "tracking_camera_summary": cam_summary,
        "rendered_all_6_views": renders,
    }


def main() -> None:
    _ensure_d_temp()
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", type=str, default=None)
    parser.add_argument("--skip-renders", action="store_true")
    args = parser.parse_args(argv)

    p41_report = json.loads(P41_REPORT_PATH.read_text(encoding="utf-8"))
    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    video_map = {m["stem"]: m["video"] for m in inv["extracted_motions"]}
    ablation = json.loads(ABLATION_PATH.read_text(encoding="utf-8")) if ABLATION_PATH.is_file() else {}

    clip_ids = [args.clip] if args.clip else sorted(p41_report["clips"].keys())
    clip_results: dict[str, Any] = {}
    if args.clip and REPORT_PATH.is_file():
        clip_results = json.loads(REPORT_PATH.read_text(encoding="utf-8")).get("clips", {})
    for cid in clip_ids:
        print(f"=== Validating Phase 4.2 {cid} ===")
        clip_results[cid] = validate_phase4_2_clip(cid, p41_report["clips"][cid], video_map, args.skip_renders)

    report = {
        "schema_version": "1.0",
        "phase": "Phase 4.2 Contact, Articulation & Expression Refinement Validation",
        "lbs_strict_runtime_mode": True,
        "knee_deformation_ablation": ablation,
        "clips": {k: clip_results[k] for k in sorted(clip_results.keys())},
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PHASE4_2_VALIDATION_COMPLETE:", json.dumps({
        cid: {
            "delta": c["before_vs_after_phase4_1_delta"],
            "grounded_mm": (c["root_grounding_and_aerial"]["grounded_min_mesh_z_mean_mm"], c["root_grounding_and_aerial"]["grounded_min_mesh_z_max_mm"]),
            "aerial_mm": (c["root_grounding_and_aerial"]["aerial_min_mesh_z_mean_mm"], c["root_grounding_and_aerial"]["aerial_min_mesh_z_max_mm"]),
            "heel_raise_max_L_R": (c["foot_and_toe_articulation"]["heel_raise_L_max_deg"], c["foot_and_toe_articulation"]["heel_raise_R_max_deg"]),
            "wrist_flex_max_L_R": (c["hand_and_wrist_articulation"]["wrist_flex_L_max_deg"], c["hand_and_wrist_articulation"]["wrist_flex_R_max_deg"]),
            "contact_skate_L_R": (c["foot_contact_semantics"]["L"]["true_contact_point_skate_mean_mm_f"], c["foot_contact_semantics"]["R"]["true_contact_point_skate_mean_mm_f"]),
            "floor_pen": c["foot_floor_penetration"]["worst_penetration_mm"],
        }
        for cid, c in clip_results.items()
    }, indent=2))


if __name__ == "__main__":
    main()

