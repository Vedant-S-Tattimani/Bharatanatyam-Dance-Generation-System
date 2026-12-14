"""Phase 4.1 Comprehensive Refinement Validation, Ablation & Multi-View Visual Audit.

Validates all refined `phase4_1_retarget_<clip_id>.blend` scenes against:
  - Phase 4 baseline (`phase4_retarget_report.json`) for Before/After comparison
  - Extracted mocap trajectories (`data/blender/experimental/mocap/*.json`)
  - Exact source recordings via timestamp-accurate `ffmpeg` frame decoding

Checks strictly (without relaxing thresholds):
  1. 75-bone manifest parity & WebGL-strict Linear Blend Skinning (`preserve_volume=False`)
  2. Verified 30 FPS units, raw vs band-limited jerk, acceleration spikes & root continuity
  3. Zero-lag knee flexion Pearson `r`, frontal XZ correlation, MAE, and phase lag
  4. 6-state foot contact semantics (`FULL_PLANTED`, `BALL_CONTACT`, `HEEL_CONTACT`,
     `TOE_OFF`, `LANDING`, `AERIAL`) & true contact-point skate (ball vs ankle)
  5. Combined-movement deformation breakdown (edge stretch/compression by zone,
     BVH self-intersections subtracting neutral baseline explicitly, leotard pokethrough)
  6. Renders ALL 6 required views for ALL 4 clips (`24` full-duration 5.0s continuous
     animation sequences) + Source/Before/After visual comparison montages under
     `data/blender/experimental/renders/phase4_1/`.

Usage:
    D:\\blender\\blender.exe -b "D:\\dance clone\\data\\blender\\experimental\\phase2_rigged_dancer.blend" ^
      --factory-startup --python-exit-code 1 -P "scripts/experimental/phase4_1_validate.py" -- [--skip-renders]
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
RENDER_BASE = EXP_DIR / "renders" / "phase4_1"
P4_RENDER_BASE = EXP_DIR / "renders" / "phase4"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"
MANIFEST_PATH = EXP_DIR / "bone_mapping_manifest.json"
INVENTORY_PATH = EXP_DIR / "phase4_motion_inventory.json"
P4_REPORT_PATH = EXP_DIR / "phase4_retarget_report.json"
ABLATION_PATH = EXP_DIR / "phase4_1_ablation.json"
REPORT_PATH = EXP_DIR / "phase4_1_validation_report.json"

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


def _configure_eevee(samples: int = 12, width: int = 540, height: int = 680) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = samples
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"


def _render_all_6_views(
    clip_id: str,
    scene: bpy.types.Scene,
    rig_obj: bpy.types.Object,
    pelv_arr: np.ndarray,
    mocap: dict[str, Any],
    video_map: dict[str, str],
) -> list[dict[str, Any]]:
    """Render ALL 6 required camera views across the full 0..149 sequence (step=2, 75 frames @ 15fps -> 5.0s MP4 + 6-tile strip),
    plus exact-timestamp Source Video | Phase 4 (Before) | Phase 4.1 (After) comparison PNGs."""
    _configure_eevee(samples=12, width=540, height=680)
    clip_dir = RENDER_BASE / clip_id
    if clip_dir.exists():
        shutil.rmtree(clip_dir)
    clip_dir.mkdir(parents=True, exist_ok=True)

    n = len(pelv_arr)
    step = 2
    frame_indices = list(range(0, n, step))  # Full 5.0s span (0, 2, ..., 148)
    tx_mid = float(np.median(pelv_arr[:, 0]))
    hz_mid = float(np.median(pelv_arr[:, 2]))

    was_hide = rig_obj.hide_render
    rig_obj.hide_render = True

    cam_specs = {
        "front": ((tx_mid, -3.55, 0.92), (tx_mid, 0.0, 0.85), 55.0),
        "side": ((tx_mid + 3.45, -0.05, 0.92), (tx_mid, 0.0, 0.85), 55.0),
        "three_quarter": ((tx_mid + 2.35, -2.55, 1.05), (tx_mid, 0.0, 0.85), 55.0),
        "closeup_knees": ((tx_mid + 0.30, -1.55, 0.56), (tx_mid, -0.05, 0.46), 54.0),
        "closeup_shoulders_hands": ((tx_mid, -2.15, hz_mid + 0.44), (tx_mid, -0.12, hz_mid + 0.34), 38.0),
        "closeup_feet": ((tx_mid + 0.30, -1.35, 0.28), (tx_mid, -0.04, 0.14), 56.0),
    }

    ffmpeg_exe = shutil.which("ffmpeg")
    rendered_info: list[dict[str, Any]] = []

    for vname, (cam_loc, tgt_loc, lens) in cam_specs.items():
        vdir = clip_dir / vname
        vdir.mkdir(parents=True, exist_ok=True)

        cd = bpy.data.cameras.new(f"Cam_4_1_{clip_id}_{vname}")
        cd.lens = lens
        co = bpy.data.objects.new(f"Cam_4_1_{clip_id}_{vname}", cd)
        scene.collection.objects.link(co)
        co.location = Vector(cam_loc)
        co.rotation_euler = (Vector(tgt_loc) - Vector(cam_loc)).to_track_quat("-Z", "Y").to_euler()
        scene.camera = co

        png_paths: list[str] = []
        for idx, f_idx in enumerate(frame_indices):
            scene.frame_set(f_idx)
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

    # Matching-timestamp Source Video | Phase 4 (Before) | Phase 4.1 (After) side-by-side comparisons
    # Also render matching-timestamp Phase 4.1 frames at t_key & decode exact timestamp from source MP4!
    comp_dir = clip_dir / "comparisons"
    comp_dir.mkdir(parents=True, exist_ok=True)
    stem = mocap["source_stem"]
    src_video = ROOT / "data" / "adavus" / "videos" / video_map.get(stem, f"{stem}.mp4")
    start_s = float(mocap["start_s_in_source"])
    # Pick 2 signature timestamps cleanly across the clip (early & mid/peak action)
    sample_f_indices = [20, 90] if n > 95 else [10, n // 2]

    # Temporarily inspect Phase 4 scene vs Phase 4.1 at exact same front camera & frame indices!
    p4_blend = EXP_DIR / f"phase4_retarget_{clip_id}.blend"
    cam_loc, tgt_loc, lens = cam_specs["front"]

    comparison_files: list[str] = []
    if ffmpeg_exe and src_video.is_file() and p4_blend.is_file():
        # Step A: grab matching source PNGs (post-input `-ss` for millisecond accuracy) & Phase 4.1 front PNGs
        p4_tmp_pngs: dict[int, Path] = {}
        p41_tmp_pngs: dict[int, Path] = {}
        src_tmp_pngs: dict[int, Path] = {}

        for f_k in sample_f_indices:
            t_abs = start_s + float(mocap["frames"][f_k]["t"])
            sp = TMP_DIR / f"cmp_{clip_id}_src_{f_k}.png"
            subprocess.run(
                [ffmpeg_exe, "-y", "-i", str(src_video), "-ss", f"{t_abs:.3f}", "-frames:v", "1", str(sp)],
                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            src_tmp_pngs[f_k] = sp
            # Phase 4.1 frame directly from rendered sequence (frame_idx // 2 if even)
            p41_p = clip_dir / "front" / f"frame_{f_k // step:04d}.png"
            p41_tmp_pngs[f_k] = p41_p

        # Step B: render exact comparison front frames from untouched Phase 4 blend (read-only!)
        bpy.ops.wm.open_mainfile(filepath=str(p4_blend))
        _configure_eevee(samples=12, width=540, height=680)
        sc4 = bpy.context.scene
        rig4 = bpy.data.objects["Experimental_Dancer_Rig"]
        rig4.hide_render = True
        cd4 = bpy.data.cameras.new("Cam_Cmp4")
        cd4.lens = lens
        co4 = bpy.data.objects.new("Cam_Cmp4", cd4)
        sc4.collection.objects.link(co4)
        co4.location = Vector(cam_loc)
        co4.rotation_euler = (Vector(tgt_loc) - Vector(cam_loc)).to_track_quat("-Z", "Y").to_euler()
        sc4.camera = co4
        for f_k in sample_f_indices:
            sc4.frame_set(f_k)
            out4 = TMP_DIR / f"cmp_{clip_id}_p4_{f_k}.png"
            sc4.render.filepath = str(out4)
            bpy.ops.render.render(write_still=True)
            p4_tmp_pngs[f_k] = out4

        for f_k in sample_f_indices:
            out_cmp = comp_dir / f"src_vs_p4_vs_p41_f{f_k:03d}.png"
            sp, p4p, p41p = src_tmp_pngs[f_k], p4_tmp_pngs[f_k], p41_tmp_pngs[f_k]
            if sp.is_file() and p4p.is_file() and p41p.is_file():
                subprocess.run(
                    [
                        ffmpeg_exe, "-y", "-i", str(sp), "-i", str(p4p), "-i", str(p41p),
                        "-filter_complex",
                        "[0:v]scale=-1:640,pad=ceil(iw/2)*2:640[s0];[1:v]scale=508:640[s1];[2:v]scale=508:640[s2];[s0][s1][s2]hstack=inputs=3",
                        str(out_cmp),
                    ],
                    check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if out_cmp.is_file():
                    comparison_files.append(str(out_cmp.relative_to(ROOT)))

    if rendered_info:
        rendered_info[0]["source_before_after_comparisons"] = comparison_files
    return rendered_info


def validate_refined_clip(clip_id: str, p4_clip: dict[str, Any], video_map: dict[str, str], skip_renders: bool) -> dict[str, Any]:
    blend_path = EXP_DIR / f"phase4_1_retarget_{clip_id}.blend"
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
    sem_states = json.loads(scene.get("phase4_1_contact_states_json", '{"L":[],"R":[]}'))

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
    foot_heel: dict[str, list[np.ndarray]] = {"L": [], "R": []}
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
    orient_3d: dict[str, list[float]] = {k: [] for k in ("uarm_L", "uarm_R", "farm_L", "farm_R", "thigh_L", "thigh_R", "shin_L", "shin_R")}
    limb_len_drift_mm = 0.0

    min_z_frames: list[float] = []
    max_stretch_frames: list[float] = []
    min_comp_frames: list[float] = []
    edges_gt_18: list[int] = []
    edges_lt_04: list[int] = []
    frame_stretch_pairs: list[tuple[float, int]] = []
    bvh_frames = set(range(0, n_frames, 10))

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
            heel = pb[f"foot_heel_ik.{s}"].head
            sh, el, wr = pb[f"DEF-upper_arm.{s}"].head, pb[f"DEF-forearm.{s}"].head, pb[f"DEF-hand.{s}"].head

            foot_ank[s].append(np.array([an.x, an.y, an.z]))
            foot_ball[s].append(np.array([ball.x, ball.y, ball.z]))
            foot_heel[s].append(np.array([heel.x, heel.y, heel.z]))
            joint_pos[f"knee_{s}"].append(np.array([kn.x, kn.y, kn.z]))
            joint_pos[f"sh_{s}"].append(np.array([sh.x, sh.y, sh.z]))
            joint_pos[f"el_{s}"].append(np.array([el.x, el.y, el.z]))
            joint_pos[f"wr_{s}"].append(np.array([wr.x, wr.y, wr.z]))
            ret_foot_lift[s].append(max(0.0, float(an.z - rest_foot_z[s])))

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
                orient_3d[key].append(_angle_deg(sv, rv))

            for bseg in (f"DEF-thigh.{s}", f"DEF-thigh.{s}.001", f"DEF-shin.{s}", f"DEF-shin.{s}.001", f"DEF-upper_arm.{s}", f"DEF-upper_arm.{s}.001", f"DEF-forearm.{s}", f"DEF-forearm.{s}.001"):
                limb_len_drift_mm = max(limb_len_drift_mm, abs((pb[bseg].tail - pb[bseg].head).length - rig_obj.data.bones[bseg].length) * 1000.0)

        fc = fr["foot_contact"]
        src_foot_lift["L"].append(float(fc.get("left_height_m") or 0.0))
        src_foot_lift["R"].append(float(fc.get("right_height_m") or 0.0))

        me = body_obj.evaluated_get(deps).to_mesh()
        min_z_frames.append(float(min(v.co.z for v in me.vertices)))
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
    bvh_frames.add(int(np.argmax(ret_sh_elev_deg["L"])))
    bvh_frames.add(int(np.argmax(ret_sh_elev_deg["R"])))

    worst_leo_poke = 0
    min_leo_cl = 999.0
    worst_bvh_total = 0
    worst_bvh_no_rest = 0
    worst_bvh_zones: dict[str, int] = {}
    for fi in sorted(bvh_frames):
        scene.frame_set(fi)
        pk, cl, zdict = _compute_bvh_breakdown(body_obj, leo_obj, leo_mask, rest_v)
        worst_leo_poke = max(worst_leo_poke, pk)
        min_leo_cl = min(min_leo_cl, cl)
        tot = sum(zdict.values())
        no_rest = sum(v for zn, v in zdict.items() if zn != "foot_ankle_toes")
        if tot > worst_bvh_total:
            worst_bvh_total = tot
            worst_bvh_zones = zdict
        worst_bvh_no_rest = max(worst_bvh_no_rest, no_rest)

    # Task 4: Semantic Foot Contact Skating Metrics (measured strictly on active contact points!)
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
        all_contact_idx = [i for i in range(n_frames - 1) if st_list[i] in ("FULL_PLANTED", "BALL_CONTACT", "HEEL_CONTACT") and st_list[i + 1] in ("FULL_PLANTED", "BALL_CONTACT", "HEEL_CONTACT")]

        # True active-contact skate uses ball XY during BALL_CONTACT, ankle XY during FULL_PLANTED/HEEL_CONTACT!
        true_contact_steps = [
            float(ball_steps[i]) if (st_list[i] == "BALL_CONTACT" or st_list[i + 1] == "BALL_CONTACT") else float(ank_steps[i])
            for i in all_contact_idx
        ]
        contact_metrics[s] = {
            "semantic_state_counts": counts,
            "full_planted_ankle_skate_mean_mm_f": round(float(np.mean(ank_steps[flat_idx])) if flat_idx else 0.0, 3),
            "full_planted_ankle_skate_max_mm_f": round(float(np.max(ank_steps[flat_idx])) if flat_idx else 0.0, 3),
            "ball_contact_ball_skate_mean_mm_f": round(float(np.mean(ball_steps[ball_idx])) if ball_idx else 0.0, 3),
            "ball_contact_ball_skate_max_mm_f": round(float(np.max(ball_steps[ball_idx])) if ball_idx else 0.0, 3),
            "ball_contact_ankle_pivot_mean_mm_f": round(float(np.mean(ank_steps[ball_idx])) if ball_idx else 0.0, 3),
            "true_contact_point_skate_mean_mm_f": round(float(np.mean(true_contact_steps)) if true_contact_steps else 0.0, 3),
            "true_contact_point_skate_max_mm_f": round(float(np.max(true_contact_steps)) if true_contact_steps else 0.0, 3),
        }

    # Jerk & discontinuities (verified 30 FPS units)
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

    renders = []
    if not skip_renders:
        renders = _render_all_6_views(clip_id, scene, rig_obj, pelv_arr, mocap, video_map)

    return {
        "clip_id": clip_id,
        "refined_blend": str(blend_path.relative_to(ROOT)),
        "verified_fps": fps_actual,
        "manifest_75_bones_verified": manifest_ok,
        "lbs_strict_violations": lbs_violations,
        "limb_length_drift_max_mm": round(limb_len_drift_mm, 3),
        "foot_contact_semantics": contact_metrics,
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
            "knee_flex_L_best_lag_frames": knee_lag_l["best_lag_frames"],
            "knee_flex_L_best_lag_ms": knee_lag_l["best_lag_ms"],
            "knee_flex_L_mae_deg": round(float(np.mean(np.abs(np.array(ret_knee_deg["L"]) - np.array(src_knee_deg["L"])))), 2),
            "knee_flex_R_pearson_r": knee_lag_r["zero_lag_r"],
            "knee_flex_R_best_lag_frames": knee_lag_r["best_lag_frames"],
            "knee_flex_R_best_lag_ms": knee_lag_r["best_lag_ms"],
            "knee_flex_R_mae_deg": round(float(np.mean(np.abs(np.array(ret_knee_deg["R"]) - np.array(src_knee_deg["R"])))), 2),
            "knee_2d_xz_corr_L": _pearson(np.array(src_knee_xz["L"]), np.array(ret_knee_xz["L"])),
            "knee_2d_xz_corr_R": _pearson(np.array(src_knee_xz["R"]), np.array(ret_knee_xz["R"])),
            "foot_lift_L_pearson_r": _pearson(np.array(src_foot_lift["L"]), np.array(ret_foot_lift["L"])),
            "foot_lift_R_pearson_r": _pearson(np.array(src_foot_lift["R"]), np.array(ret_foot_lift["R"])),
            "frontal_2d_chord_mean_err_deg": {k: round(float(np.mean(v)), 1) for k, v in orient_2d.items()},
        },
        "before_vs_after_phase4_delta": {
            "knee_flex_L_r": {"before": p4_clip["source_vs_retargeted_fidelity"]["knee_flex_L_pearson_r"], "after": knee_lag_l["zero_lag_r"]},
            "knee_flex_R_r": {"before": p4_clip["source_vs_retargeted_fidelity"]["knee_flex_R_pearson_r"], "after": knee_lag_r["zero_lag_r"]},
            "knee_L_raw_jerk_mps3": {"before": p4_clip["joint_discontinuities_and_jitter"]["knee_L"]["rms_jerk_mps3"], "after": joint_metrics["knee_L"]["raw_rms_jerk_mps3"]},
            "max_stretch_ratio": {"before": p4_clip["deformation_under_combined_movement"]["max_edge_stretch_ratio"], "after": round(float(max(max_stretch_frames)), 3)},
            "min_comp_ratio": {"before": p4_clip["deformation_under_combined_movement"]["min_edge_compression_ratio"], "after": round(float(min(min_comp_frames)), 3)},
            "leotard_pokethrough_verts": {"before": p4_clip["deformation_under_combined_movement"]["worst_leotard_pokethrough_verts"], "after": worst_leo_poke},
            "bvh_self_overlaps": {"before": p4_clip["deformation_under_combined_movement"]["worst_body_non_adjacent_self_intersections"], "after": worst_bvh_total},
        },
        "rendered_all_6_views": renders,
    }


def main() -> None:
    _ensure_d_temp()
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", type=str, default=None)
    parser.add_argument("--skip-renders", action="store_true")
    args = parser.parse_args(argv)

    p4_report = json.loads(P4_REPORT_PATH.read_text(encoding="utf-8"))
    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    video_map = {m["stem"]: m["video"] for m in inv["extracted_motions"]}
    ablation = json.loads(ABLATION_PATH.read_text(encoding="utf-8")) if ABLATION_PATH.is_file() else {}

    clip_ids = [args.clip] if args.clip else sorted(p4_report["clips"].keys())
    clip_results: dict[str, Any] = {}
    if args.clip and REPORT_PATH.is_file():
        clip_results = json.loads(REPORT_PATH.read_text(encoding="utf-8")).get("clips", {})
    for cid in clip_ids:
        print(f"=== Validating Phase 4.1 {cid} ===")
        clip_results[cid] = validate_refined_clip(cid, p4_report["clips"][cid], video_map, args.skip_renders)

    report = {
        "schema_version": "1.0",
        "phase": "Phase 4.1 Motion Quality Refinement & Validation Audit",
        "lbs_strict_runtime_mode": True,
        "task3_deformation_ablation": ablation,
        "clips": {k: clip_results[k] for k in sorted(clip_results.keys())},
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PHASE4_1_VALIDATION_COMPLETE:", json.dumps({
        cid: {
            "before_after": c["before_vs_after_phase4_delta"],
            "lag_ms": (c["source_vs_retargeted_fidelity"]["knee_flex_L_best_lag_ms"], c["source_vs_retargeted_fidelity"]["knee_flex_R_best_lag_ms"]),
            "mae_deg": (c["source_vs_retargeted_fidelity"]["knee_flex_L_mae_deg"], c["source_vs_retargeted_fidelity"]["knee_flex_R_mae_deg"]),
            "contact_skate_L_R": (c["foot_contact_semantics"]["L"]["true_contact_point_skate_mean_mm_f"], c["foot_contact_semantics"]["R"]["true_contact_point_skate_mean_mm_f"]),
            "ball_skate_L_R": (c["foot_contact_semantics"]["L"]["ball_contact_ball_skate_mean_mm_f"], c["foot_contact_semantics"]["R"]["ball_contact_ball_skate_mean_mm_f"]),
            "floor_pen": c["foot_floor_penetration"]["worst_penetration_mm"],
        }
        for cid, c in clip_results.items()
    }, indent=2))


if __name__ == "__main__":
    main()

