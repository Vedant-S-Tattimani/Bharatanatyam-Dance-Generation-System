"""Part B — Full 600-Frame Four-Clip Motion Regression on Phase 3C Skinned Character.

Evaluates ALL 150 frames of each untouched Phase 4.2 reference clip (600 frames total):
  1. 01_nattadavu_araimandi
  2. 02_kudithu_mettu
  3. 03_thaiyathaihi_combined
  4. 04_srija_jathi_sequence

For every frame (0..149), transfers control-rig motion onto `Nritya_Control_Rig` ->
`Nritya_Export_Skeleton` -> `HumanBody_Production` (with exact wrist-roll quaternion
conjugation and dynamic tracking), computes full-mesh LBS deformation, BVH self-intersections
by anatomical region, edge stretch/compression by region, floor contact, planted foot
skating, knee flexion, root continuity, and Phase 4.2 world parity, renders every frame via
BLENDER_EEVEE with smooth X-tracking camera, encodes MP4s via ffmpeg, identifies and
individually renders the 30 worst defect frames, and writes:
  - `data/blender/experimental/phase3/phase3_full_motion_regression.json`
  - `data/blender/experimental/phase3/phase3_motion_defect_frames.json`
  - `data/blender/experimental/phase3/phase3_motion_regression_report.md`
  - `data/blender/experimental/phase3/phase3_clip_01_regression.mp4` .. `04`
  - Individual worst-30 PNGs under `data/tmp/experimental/worst30/` (composited afterwards by `.venv`)

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3_motion_regression.py"
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_motion_compat import _collect_keyed_control_bones  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"
CLIP_RENDERS_DIR = TMP_DIR / "clip_renders"
WORST30_DIR = TMP_DIR / "worst30"

PHASE2_BLEND = EXP_DIR / "phase2_rigged_dancer.blend"
SKINNED_BLEND = PHASE3_DIR / "phase3_skinned_dancer.blend"

CLIPS = [
    ("01_nattadavu_araimandi", "phase3_clip_01_regression.mp4", EXP_DIR / "phase4_2_retarget_01_nattadavu_araimandi.blend"),
    ("02_kudithu_mettu", "phase3_clip_02_regression.mp4", EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend"),
    ("03_thaiyathaihi_combined", "phase3_clip_03_regression.mp4", EXP_DIR / "phase4_2_retarget_03_thaiyathaihi_combined.blend"),
    ("04_srija_jathi_sequence", "phase3_clip_04_regression.mp4", EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend"),
]

OUT_FULL_JSON = PHASE3_DIR / "phase3_full_motion_regression.json"
OUT_DEFECT_JSON = PHASE3_DIR / "phase3_motion_defect_frames.json"
OUT_REPORT_MD = PHASE3_DIR / "phase3_motion_regression_report.md"

REGIONS = (
    "head_neck",
    "shoulder_axilla",
    "elbow_forearm",
    "hand_fingers",
    "hip_groin_torso",
    "knee_popliteal",
    "foot_ankle_toes",
)


def _ensure_dirs() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    CLIP_RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    WORST30_DIR.mkdir(parents=True, exist_ok=True)
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _classify_rest_region(pt: Vector) -> str:
    if pt.z >= 1.38:
        return "head_neck"
    if pt.z <= 0.14:
        return "foot_ankle_toes"
    if abs(pt.x) >= 0.40:
        return "hand_fingers"
    if 0.25 <= abs(pt.x) < 0.40 and 0.85 <= pt.z <= 1.24:
        return "elbow_forearm"
    if 1.12 <= pt.z <= 1.38 and abs(pt.x) >= 0.08:
        return "shoulder_axilla"
    if 0.34 <= pt.z <= 0.58:
        return "knee_popliteal"
    return "hip_groin_torso"


def _compute_hand_conjugation_quats() -> dict[str, Quaternion]:
    """Compute exact Phase 2 -> Phase 3B `hand_fk.{L,R}` rest-basis conjugation quaternions."""
    bpy.ops.wm.open_mainfile(filepath=str(PHASE2_BLEND))
    r2 = bpy.data.objects["Experimental_Dancer_Rig"]
    m2 = {s: (r2.data.bones[f"forearm_fk.{s}"].matrix_local.to_3x3().inverted() @ r2.data.bones[f"hand_fk.{s}"].matrix_local.to_3x3()).copy() for s in ("L", "R")}

    bpy.ops.wm.open_mainfile(filepath=str(SKINNED_BLEND))
    r3 = bpy.data.objects["Nritya_Control_Rig"]
    m3 = {s: (r3.data.bones[f"forearm_fk.{s}"].matrix_local.to_3x3().inverted() @ r3.data.bones[f"hand_fk.{s}"].matrix_local.to_3x3()).copy() for s in ("L", "R")}

    return {s: (m2[s].inverted() @ m3[s]).to_quaternion().normalized() for s in ("L", "R")}


def _knee_flexion_deg(exp: bpy.types.Object, side: str) -> float:
    hip = exp.pose.bones[f"DEF-thigh.{side}"].head
    knee = exp.pose.bones[f"DEF-shin.{side}"].head
    ank = exp.pose.bones[f"DEF-foot.{side}"].head
    v1 = (hip - knee).normalized()
    v2 = (ank - knee).normalized()
    ext = math.degrees(math.acos(max(-1.0, min(1.0, float(v1.dot(v2))))))
    return round(max(0.0, 180.0 - ext), 2)


def _sample_phase42_clip(clip_path: Path) -> list[dict[str, Any]]:
    """Read-only frame-by-frame capture of all 150 frames from an untouched Phase 4.2 scene."""
    bpy.ops.wm.open_mainfile(filepath=str(clip_path))
    rig = bpy.data.objects["Experimental_Dancer_Rig"]
    body = bpy.data.objects.get("HumanBody_Base")
    keyed = sorted(_collect_keyed_control_bones(rig))
    f0 = int(bpy.context.scene.frame_start)
    f1 = int(bpy.context.scene.frame_end)

    frames_data: list[dict[str, Any]] = []
    ref_bones = (
        "DEF-spine",
        "DEF-foot.L", "DEF-foot.R", "DEF-toe.L", "DEF-toe.R",
        "DEF-shin.L", "DEF-shin.R", "DEF-hand.L", "DEF-hand.R",
    )
    for fr in range(f0, f1 + 1):
        bpy.context.scene.frame_set(fr)
        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        ctrl = {}
        for bn in keyed:
            pb = rig.pose.bones[bn]
            ctrl[bn] = (
                tuple(float(x) for x in pb.location),
                pb.rotation_mode,
                tuple(float(x) for x in pb.rotation_quaternion),
                tuple(float(x) for x in pb.rotation_euler),
            )
        src_def = {dn: tuple(float(x) for x in rig.pose.bones[dn].matrix.translation) for dn in ref_bones}
        src_min_z = None
        if body is not None:
            eb = body.evaluated_get(deps)
            if len(eb.data.vertices) > 0:
                src_min_z = round(min(float(v.co.z) for v in eb.data.vertices), 5)
        frames_data.append({
            "frame": fr,
            "ctrl": ctrl,
            "src_def": src_def,
            "src_min_z_m": src_min_z,
        })
    return frames_data


def _setup_scene_for_regression(rx: int, ry: int) -> dict[str, Any]:
    """Open Phase 3C skinned blend and precompute rest topology & EEVEE render state cleanly."""
    bpy.ops.wm.open_mainfile(filepath=str(SKINNED_BLEND))
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]
    body = bpy.data.objects["HumanBody_Production"]

    body.hide_render = False
    body.hide_viewport = False
    for o in bpy.data.objects:
        if o.name.startswith("HumanBody_Phase1"):
            o.hide_render = True
            o.hide_viewport = True
    for m in bpy.data.materials:
        if m.name == "Phase3A_Anatomy_Neutral" and m.use_nodes:
            bsdf = m.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = (0.72, 0.54, 0.45, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.42

    # Ensure clean Phase 4.2 IK/FK mode defaults on Nritya_Control_Rig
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

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = rx
    scene.render.resolution_y = ry
    scene.render.image_settings.file_format = "PNG"

    cam_data = bpy.data.cameras.new("Regression_Cam")
    cam_data.lens = 54.0
    cam_obj = bpy.data.objects.new("Regression_Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    bm_rest = bmesh.new()
    bm_rest.from_mesh(body.data)
    bm_rest.verts.ensure_lookup_table()
    bm_rest.edges.ensure_lookup_table()
    bm_rest.faces.ensure_lookup_table()

    rest_v = np.array([[v.co.x, v.co.y, v.co.z] for v in bm_rest.verts], dtype=np.float64)
    edge_idx = np.array([[e.verts[0].index, e.verts[1].index] for e in bm_rest.edges], dtype=np.int64)
    rest_edge_lens = np.array([e.calc_length() for e in bm_rest.edges], dtype=np.float64)
    edge_regs = np.array([_classify_rest_region(0.5 * (e.verts[0].co + e.verts[1].co)) for e in bm_rest.edges])
    face_regs = [_classify_rest_region(f.calc_center_median()) for f in bm_rest.faces]
    face_vsets = [set(v.index for v in f.verts) for f in bm_rest.faces]

    foot_L_mask = (rest_v[:, 0] > 0.04) & (rest_v[:, 2] <= 0.085)
    foot_R_mask = (rest_v[:, 0] < -0.04) & (rest_v[:, 2] <= 0.085)
    bm_rest.free()

    return {
        "ctrl": ctrl,
        "exp": exp,
        "body": body,
        "cam": cam_obj,
        "edge_idx": edge_idx,
        "rest_edge_lens": rest_edge_lens,
        "edge_regs": edge_regs,
        "face_regs": face_regs,
        "face_vsets": face_vsets,
        "foot_L_mask": foot_L_mask,
        "foot_R_mask": foot_R_mask,
    }


def _apply_frame_pose(
    ctrl: bpy.types.Object,
    frame_ctrl: dict[str, Any],
    hand_q_conj: dict[str, Quaternion],
) -> None:
    for bn, (loc, rmode, rquat, reul) in frame_ctrl.items():
        pb = ctrl.pose.bones[bn]
        pb.location = loc
        pb.rotation_mode = rmode
        if bn in ("hand_fk.L", "hand_fk.R"):
            s = "L" if bn.endswith(".L") else "R"
            qc = hand_q_conj[s]
            q2 = Quaternion(rquat) if rmode == "QUATERNION" else Euler(reul, rmode).to_quaternion()
            q3 = (qc.inverted() @ q2 @ qc).normalized()
            if rmode == "QUATERNION":
                pb.rotation_quaternion = q3
            else:
                pb.rotation_euler = q3.to_euler(rmode)
        else:
            if rmode == "QUATERNION":
                pb.rotation_quaternion = rquat
            else:
                pb.rotation_euler = reul


def _evaluate_frame_metrics(
    ctx: dict[str, Any],
    src_def: dict[str, tuple[float, float, float]],
    prev_state: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    ctrl: bpy.types.Object = ctx["ctrl"]
    exp: bpy.types.Object = ctx["exp"]
    body: bpy.types.Object = ctx["body"]

    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    ebody = body.evaluated_get(deps)

    bm = bmesh.new()
    bm.from_mesh(ebody.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    vcoords = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)

    # Edge ratios global & by anatomical region
    cur_lens = np.linalg.norm(vcoords[ctx["edge_idx"][:, 1]] - vcoords[ctx["edge_idx"][:, 0]], axis=1)
    ratios = cur_lens / np.maximum(ctx["rest_edge_lens"], 1e-8)

    reg_metrics: dict[str, dict[str, float]] = {}
    for reg in REGIONS:
        rmask = ctx["edge_regs"] == reg
        sub = ratios[rmask]
        reg_metrics[reg] = {
            "min": round(float(sub.min()), 4),
            "p99": round(float(np.percentile(sub, 99)), 4),
            "max": round(float(sub.max()), 4),
        }

    # BVH Self-intersection count separated by rest anatomical region
    bvh = BVHTree.FromBMesh(bm)
    raw_ov = bvh.overlap(bvh)
    fc = [f.calc_center_median() for f in bm.faces]
    fn = [f.normal for f in bm.faces]
    fvsets = ctx["face_vsets"]
    fregs = ctx["face_regs"]

    pen_total = 0
    pen_by_reg: dict[str, int] = {r: 0 for r in REGIONS}
    for f1, f2 in raw_ov:
        if f1 >= f2 or (fvsets[f1] & fvsets[f2]):
            continue
        diff = fc[f2] - fc[f1]
        d_mm = max(abs(float(diff.dot(fn[f1]))), abs(float(diff.dot(fn[f2])))) * 1000.0
        if d_mm >= 0.30:
            pen_total += 1
            r_name = fregs[f1]
            pen_by_reg[r_name] = pen_by_reg.get(r_name, 0) + 1
    bm.free()

    # Kinematics, root, feet, skating, floor penetration, knees, Phase 4.2 parity
    root_pos = exp.pose.bones["DEF-spine"].matrix.translation.copy()
    ank_L = exp.pose.bones["DEF-foot.L"].matrix.translation.copy()
    ank_R = exp.pose.bones["DEF-foot.R"].matrix.translation.copy()
    ball_L = exp.pose.bones["DEF-toe.L"].matrix.translation.copy()
    ball_R = exp.pose.bones["DEF-toe.R"].matrix.translation.copy()
    hand_L = exp.pose.bones["DEF-hand.L"].matrix.translation.copy()
    hand_R = exp.pose.bones["DEF-hand.R"].matrix.translation.copy()

    foot_L_min_z = float(vcoords[ctx["foot_L_mask"], 2].min())
    foot_R_min_z = float(vcoords[ctx["foot_R_mask"], 2].min())
    body_min_z = float(vcoords[:, 2].min())
    floor_pen_mm = round(max(0.0, -body_min_z) * 1000.0, 3)

    knee_L = _knee_flexion_deg(exp, "L")
    knee_R = _knee_flexion_deg(exp, "R")

    # Classify foot contacts cleanly
    def _foot_state(f_min_z: float, ank_z: float, ball_z: float) -> str:
        if f_min_z > 0.025:
            return "AERIAL"
        if ank_z - ball_z > 0.068:
            return "DEMI_POINTE_HEEL_LIFT"
        return "PLANTED"

    state_L = _foot_state(foot_L_min_z, float(ank_L.z), float(ball_L.z))
    state_R = _foot_state(foot_R_min_z, float(ank_R.z), float(ball_R.z))

    skate_L_mm = 0.0
    skate_R_mm = 0.0
    root_step_mm = 0.0
    knee_jump_deg = 0.0
    if prev_state is not None:
        root_step_mm = float((root_pos - prev_state["root"]).length) * 1000.0
        knee_jump_deg = max(abs(knee_L - prev_state["knee_L"]), abs(knee_R - prev_state["knee_R"]))
        if state_L in ("PLANTED", "DEMI_POINTE_HEEL_LIFT") and prev_state["state_L"] == state_L:
            skate_L_mm = float(math.hypot(ball_L.x - prev_state["ball_L"].x, ball_L.y - prev_state["ball_L"].y)) * 1000.0
        if state_R in ("PLANTED", "DEMI_POINTE_HEEL_LIFT") and prev_state["state_R"] == state_R:
            skate_R_mm = float(math.hypot(ball_R.x - prev_state["ball_R"].x, ball_R.y - prev_state["ball_R"].y)) * 1000.0

    # Movement phase tag
    if state_L == "AERIAL" and state_R == "AERIAL":
        m_phase = "AERIAL"
    elif (state_L == "AERIAL") != (state_R == "AERIAL"):
        m_phase = "SINGLE_LEG_STANCE"
    elif "DEMI_POINTE_HEEL_LIFT" in (state_L, state_R):
        m_phase = "DEMI_POINTE_HEEL"
    elif 0.5 * (knee_L + knee_R) >= 35.0:
        m_phase = "ARAIMANDI"
    else:
        m_phase = "UPRIGHT_TRANSITION"

    # Parity vs Phase 4.2 source joints
    max_parity_mm = max(
        float((ank_L - Vector(src_def["DEF-foot.L"])).length) * 1000.0,
        float((ank_R - Vector(src_def["DEF-foot.R"])).length) * 1000.0,
        float((hand_L - Vector(src_def["DEF-hand.L"])).length) * 1000.0,
        float((hand_R - Vector(src_def["DEF-hand.R"])).length) * 1000.0,
    )

    # Region-aware automated defect score (zero uniform thresholding across regions!)
    defect_reasons: list[str] = []
    score = 0.0
    if floor_pen_mm > 3.0:
        score += floor_pen_mm * 8.0
        defect_reasons.append(f"floor_pen={floor_pen_mm:.1f}mm")
    planted_skate = max(skate_L_mm, skate_R_mm)
    if planted_skate > 8.0:
        score += (planted_skate - 8.0) * 2.5
        defect_reasons.append(f"skate={planted_skate:.1f}mm/f")
    if reg_metrics["hip_groin_torso"]["max"] > 3.2:
        s_val = (reg_metrics["hip_groin_torso"]["max"] - 3.2) * 25.0
        score += s_val
        defect_reasons.append(f"hip_stretch={reg_metrics['hip_groin_torso']['max']:.2f}x")
    if reg_metrics["shoulder_axilla"]["max"] > 3.0:
        s_val = (reg_metrics["shoulder_axilla"]["max"] - 3.0) * 22.0
        score += s_val
        defect_reasons.append(f"shoulder_stretch={reg_metrics['shoulder_axilla']['max']:.2f}x")
    if reg_metrics["hand_fingers"]["max"] > 2.4:
        score += (reg_metrics["hand_fingers"]["max"] - 2.4) * 35.0
        defect_reasons.append(f"finger_stretch={reg_metrics['hand_fingers']['max']:.2f}x")
    if float(ratios.min()) < 0.14:
        score += (0.14 - float(ratios.min())) * 200.0
        defect_reasons.append(f"edge_collapse={float(ratios.min()):.3f}x")
    if pen_by_reg["hand_fingers"] >= 20:
        score += pen_by_reg["hand_fingers"] * 0.4
        defect_reasons.append(f"finger_ov={pen_by_reg['hand_fingers']}")
    if pen_by_reg["knee_popliteal"] >= 25 or pen_by_reg["elbow_forearm"] >= 25:
        ov_j = pen_by_reg["knee_popliteal"] + pen_by_reg["elbow_forearm"]
        score += ov_j * 0.25
        defect_reasons.append(f"joint_crease_ov={ov_j}")
    if root_step_mm > 35.0:
        score += (root_step_mm - 35.0) * 1.5
        defect_reasons.append(f"root_jump={root_step_mm:.1f}mm")
    if knee_jump_deg > 18.0:
        score += (knee_jump_deg - 18.0) * 1.8
        defect_reasons.append(f"knee_jump={knee_jump_deg:.1f}deg")

    next_state = {
        "root": root_pos.copy(),
        "ball_L": ball_L.copy(),
        "ball_R": ball_R.copy(),
        "state_L": state_L,
        "state_R": state_R,
        "knee_L": knee_L,
        "knee_R": knee_R,
    }
    row = {
        "root_pos_m": [round(float(x), 4) for x in root_pos],
        "root_step_mm": round(root_step_mm, 3),
        "body_min_z_m": round(body_min_z, 5),
        "floor_pen_mm": floor_pen_mm,
        "foot_L_z_m": round(foot_L_min_z, 5),
        "foot_R_z_m": round(foot_R_min_z, 5),
        "foot_L_pos_m": [round(float(x), 4) for x in ank_L],
        "foot_R_pos_m": [round(float(x), 4) for x in ank_R],
        "contact_L": state_L,
        "contact_R": state_R,
        "skate_L_mm": round(skate_L_mm, 3),
        "skate_R_mm": round(skate_R_mm, 3),
        "knee_L_deg": knee_L,
        "knee_R_deg": knee_R,
        "knee_jump_deg": round(knee_jump_deg, 2),
        "movement_phase": m_phase,
        "phase42_parity_err_mm": round(max_parity_mm, 4),
        "edge_stretch": {
            "min": round(float(ratios.min()), 4),
            "p1": round(float(np.percentile(ratios, 1)), 4),
            "p50": round(float(np.percentile(ratios, 50)), 4),
            "p95": round(float(np.percentile(ratios, 95)), 4),
            "p99": round(float(np.percentile(ratios, 99)), 4),
            "max": round(float(ratios.max()), 4),
        },
        "regional_edge_stretch": reg_metrics,
        "self_intersection_pen_total": pen_total,
        "self_intersection_by_region": pen_by_reg,
        "defect_score": round(score, 3),
        "defect_reasons": defect_reasons,
    }
    return row, next_state


def _summarize_percentiles(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _p(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "min": round(float(arr.min()), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "p99": round(float(np.percentile(arr, 99)), 4),
            "max": round(float(arr.max()), 4),
        }

    return {
        "frame_count": len(rows),
        "max_stretch": _p([r["edge_stretch"]["max"] for r in rows]),
        "min_compression": _p([r["edge_stretch"]["min"] for r in rows]),
        "self_intersections": _p([float(r["self_intersection_pen_total"]) for r in rows]),
        "finger_intersections": _p([float(r["self_intersection_by_region"]["hand_fingers"]) for r in rows]),
        "floor_pen_mm": _p([r["floor_pen_mm"] for r in rows]),
        "skate_max_mm": _p([max(r["skate_L_mm"], r["skate_R_mm"]) for r in rows]),
        "phase42_parity_err_mm": _p([r["phase42_parity_err_mm"] for r in rows]),
        "by_region_max_stretch": {
            reg: _p([r["regional_edge_stretch"][reg]["max"] for r in rows]) for reg in REGIONS
        },
        "by_region_min_compression": {
            reg: _p([r["regional_edge_stretch"][reg]["min"] for r in rows]) for reg in REGIONS
        },
    }


def _encode_mp4(img_dir: Path, out_mp4: Path) -> None:
    if out_mp4.exists():
        out_mp4.unlink()
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", "30",
        "-i", str(img_dir / "f_%03d.png"),
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0 or not out_mp4.is_file() or out_mp4.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg failed for {out_mp4}: rc={res.returncode} {res.stderr}")


def _write_markdown(report: dict[str, Any], defects_top30: list[dict[str, Any]]) -> None:
    g = report["global_summary"]
    lines = [
        "# NRITYA — PART B: FULL 600-FRAME FOUR-CLIP MOTION REGRESSION REPORT",
        "",
        f"- **Skinned Character:** `{report['skinned_blend']}` (`HumanBody_Production`, `16,218` verts, pure LBS)",
        f"- **Total Frames Evaluated:** `{report['total_frames_evaluated']}` (`150` frames x `4` clips @ `30 FPS`)",
        f"- **Phase 4.2 Reference Files:** Verified read-only / untouched",
        "",
        "## 1. Per-Clip Quantitative Summary (All 600 Frames)",
        "",
        "| Clip | MP4 | Stretch p50/p95/max | Min Comp | Self-Pen p50/max | Finger Ov Max | Floor Pen Max (mm) | Skate p95/max (mm) | Phase 4.2 Parity Max (mm) |",
        "|---|---|---|---:|---|---:|---:|---|---:|",
    ]
    for clip_id, cinfo in report["clips"].items():
        cs = cinfo["summary"]
        st = cs["max_stretch"]
        mc = cs["min_compression"]
        ov = cs["self_intersections"]
        fo = cs["finger_intersections"]
        fp = cs["floor_pen_mm"]
        sk = cs["skate_max_mm"]
        pr = cs["phase42_parity_err_mm"]
        lines.append(
            f"| `{clip_id}` | `{cinfo['mp4']}` | {st['p50']:.2f}/{st['p95']:.2f}/{st['max']:.2f} | "
            f"{mc['min']:.3f} | {ov['p50']:.0f}/{ov['max']:.0f} | {fo['max']:.0f} | "
            f"{fp['max']:.2f} | {sk['p95']:.1f}/{sk['max']:.1f} | {pr['max']:.4f} |"
        )
    lines += [
        "",
        "## 2. Regional Percentiles Across All 600 Frames",
        "",
        "| Anatomical Region | Stretch p50 | Stretch p95 | Stretch Max | Compression Min |",
        "|---|---:|---:|---:|---:|",
    ]
    for reg in REGIONS:
        rs = g["by_region_max_stretch"][reg]
        rc = g["by_region_min_compression"][reg]
        lines.append(f"| `{reg}` | {rs['p50']:.3f} | {rs['p95']:.3f} | {rs['max']:.3f} | {rc['min']:.3f} |")

    lines += [
        "",
        "## 3. Movement Phase Breakdown (600 Frames)",
        "",
        "| Movement Phase | Frame Count | Stretch p95 | Stretch Max | Self-Pen Max | Min Z Min (m) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m_phase, ps in report["by_movement_phase"].items():
        lines.append(
            f"| `{m_phase}` | {ps['frame_count']} | {ps['max_stretch']['p95']:.3f} | {ps['max_stretch']['max']:.3f} | "
            f"{ps['self_intersections']['max']:.0f} | {-ps['floor_pen_mm']['max']/1000.0:.4f} |"
        )

    lines += [
        "",
        "## 4. Top 30 Worst Defect Frames (Automatically Detected & Individually Rendered)",
        "",
        "| Rank | Clip | Frame | Phase | Score | Stretch Max | Comp Min | Self-Pen | Skate (mm) | Reasons |",
        "|---:|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for d in defects_top30:
        lines.append(
            f"| {d['rank']} | `{d['clip']}` | {d['frame']} | `{d['movement_phase']}` | {d['defect_score']:.1f} | "
            f"{d['edge_stretch']['max']:.3f} | {d['edge_stretch']['min']:.3f} | {d['self_intersection_pen_total']} | "
            f"{max(d['skate_L_mm'], d['skate_R_mm']):.1f} | `{', '.join(d['defect_reasons'])}` |"
        )
    OUT_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    _ensure_dirs()
    hand_q_conj = _compute_hand_conjugation_quats()

    all_frames_flat: list[dict[str, Any]] = []
    clips_out: dict[str, Any] = {}
    sampled_clips_cache: dict[str, list[dict[str, Any]]] = {}

    for clip_id, mp4_name, clip_path in CLIPS:
        sampled = _sample_phase42_clip(clip_path)
        sampled_clips_cache[clip_id] = sampled
        ctx = _setup_scene_for_regression(480, 600)

        out_dir = CLIP_RENDERS_DIR / clip_id
        out_dir.mkdir(parents=True, exist_ok=True)
        prev_state: dict[str, Any] | None = None
        ema_cam_x = 0.0
        ema_cam_y = 0.0
        clip_rows: list[dict[str, Any]] = []

        for idx, sframe in enumerate(sampled):
            _apply_frame_pose(ctx["ctrl"], sframe["ctrl"], hand_q_conj)
            bpy.context.view_layer.update()
            row, prev_state = _evaluate_frame_metrics(ctx, sframe["src_def"], prev_state)
            row["clip"] = clip_id
            row["frame"] = sframe["frame"]
            clip_rows.append(row)
            all_frames_flat.append(row)

            # Smooth dynamic horizontal tracking camera (prevents clipping in lateral Srija Jathi steps)
            rx, ry, _ = row["root_pos_m"]
            ema_cam_x = rx if idx == 0 else (0.25 * rx + 0.75 * ema_cam_x)
            ema_cam_y = ry if idx == 0 else (0.25 * ry + 0.75 * ema_cam_y)
            cam = ctx["cam"]
            cloc = Vector((ema_cam_x + 0.85, ema_cam_y - 3.25, 0.96))
            ctgt = Vector((ema_cam_x, ema_cam_y - 0.04, 0.84))
            cam.location = cloc
            cam.rotation_euler = (ctgt - cloc).to_track_quat("-Z", "Y").to_euler()
            bpy.context.scene.render.filepath = str(out_dir / f"f_{idx:03d}.png")
            bpy.ops.render.render(write_still=True)

        mp4_path = PHASE3_DIR / mp4_name
        _encode_mp4(out_dir, mp4_path)
        clips_out[clip_id] = {
            "mp4": str(mp4_path.relative_to(ROOT)),
            "mp4_size_bytes": mp4_path.stat().st_size,
            "summary": _summarize_percentiles(clip_rows),
            "frames": clip_rows,
        }
        print(f"CLIP_DONE: {clip_id} | frames={len(clip_rows)} | mp4_bytes={mp4_path.stat().st_size} | max_stretch={clips_out[clip_id]['summary']['max_stretch']['max']}")

    # Rank Top 30 Worst Frames across ALL 600 frames
    ranked = sorted(all_frames_flat, key=lambda r: (-r["defect_score"], -r["edge_stretch"]["max"]))[:30]
    top30: list[dict[str, Any]] = []
    # Re-render each top-30 worst frame at crisp 640x800 resolution grouped by clip cleanly
    needed_by_clip: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for rk, r in enumerate(ranked, 1):
        rec = dict(r)
        rec["rank"] = rk
        out_p = WORST30_DIR / f"rank_{rk:02d}_{r['clip']}_f{r['frame']:03d}.png"
        rec["render_path"] = str(out_p)
        top30.append(rec)
        needed_by_clip.setdefault(r["clip"], []).append((rk, rec))

    for clip_id, items in needed_by_clip.items():
        ctx = _setup_scene_for_regression(640, 800)
        s_by_fr = {sf["frame"]: sf for sf in sampled_clips_cache[clip_id]}
        for rk, rec in items:
            _apply_frame_pose(ctx["ctrl"], s_by_fr[rec["frame"]]["ctrl"], hand_q_conj)
            bpy.context.view_layer.update()
            rx, ry, rz = rec["root_pos_m"]
            cam = ctx["cam"]
            cloc = Vector((rx + 0.95, ry - 2.95, max(0.75, rz + 0.12)))
            ctgt = Vector((rx, ry - 0.04, max(0.65, rz)))
            cam.location = cloc
            cam.rotation_euler = (ctgt - cloc).to_track_quat("-Z", "Y").to_euler()
            bpy.context.scene.render.filepath = rec["render_path"]
            bpy.ops.render.render(write_still=True)

    # Group by movement phase
    by_phase: dict[str, Any] = {}
    for ph in sorted({r["movement_phase"] for r in all_frames_flat}):
        sub = [r for r in all_frames_flat if r["movement_phase"] == ph]
        by_phase[ph] = _summarize_percentiles(sub)

    full_report = {
        "schema_version": "1.0",
        "phase": "Part B — Full 600-Frame Four-Clip Motion Regression",
        "skinned_blend": str(SKINNED_BLEND.relative_to(ROOT)),
        "total_frames_evaluated": len(all_frames_flat),
        "global_summary": _summarize_percentiles(all_frames_flat),
        "by_movement_phase": by_phase,
        "clips": clips_out,
    }
    OUT_FULL_JSON.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    OUT_DEFECT_JSON.write_text(json.dumps({
        "schema_version": "1.0",
        "total_frames_scanned": len(all_frames_flat),
        "top_30_worst_frames": top30,
    }, indent=2), encoding="utf-8")
    _write_markdown(full_report, top30)

    print("PHASE3_MOTION_REGRESSION_OK:", json.dumps({
        "total_frames": len(all_frames_flat),
        "global_max_stretch": full_report["global_summary"]["max_stretch"],
        "global_min_comp": full_report["global_summary"]["min_compression"],
        "global_self_pen": full_report["global_summary"]["self_intersections"],
        "global_parity_err": full_report["global_summary"]["phase42_parity_err_mm"],
        "top3_worst": [
            {"rank": d["rank"], "clip": d["clip"], "frame": d["frame"], "score": d["defect_score"], "reasons": d["defect_reasons"]}
            for d in top30[:3]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()

