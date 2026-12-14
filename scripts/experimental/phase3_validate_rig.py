"""Stage D — Bone Orientation, Symmetry, Hierarchy & Rest-Pose Validation for Phase 3B.

Runs inside Blender 5.3.0 headless Python against `phase3_rigged_dancer.blend`
and compares against Phase 2 baseline (`phase3_rig_baseline.json` + `bone_mapping_manifest.json`).

Produces:
  - `data/blender/experimental/phase3/phase3_rig_validation.json`

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3_validate_rig.py"
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

RIGGED_BLEND = PHASE3_DIR / "phase3_rigged_dancer.blend"
CAND_MANIFEST = PHASE3_DIR / "phase3_bone_mapping_manifest.json"
ORIG_MANIFEST = EXP_DIR / "bone_mapping_manifest.json"
BASELINE_JSON = PHASE3_DIR / "phase3_rig_baseline.json"
OUT_VALIDATION = PHASE3_DIR / "phase3_rig_validation.json"


def _ensure_d_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _twist_offset_deg(parent_mat: Matrix, child_mat: Matrix) -> float:
    cy = child_mat.col[1].to_3d().normalized()
    cx = child_mat.col[0].to_3d().normalized()
    px = parent_mat.col[0].to_3d().normalized()
    px_proj = px - cy * px.dot(cy)
    if px_proj.length < 1e-6:
        return 0.0
    px_proj.normalize()
    ang = math.degrees(px_proj.angle(cx, 0.0))
    sign = 1.0 if px_proj.cross(cx).dot(cy) >= 0.0 else -1.0
    return round(sign * ang, 4)


def _is_point_inside_mesh(bvh: BVHTree, pt: Vector) -> tuple[bool, float]:
    """Ray-parity test along +Z / +X plus unsigned surface distance."""
    loc, _, _, dist = bvh.find_nearest(pt)
    signed_dist = float(dist) if loc is not None else 999.0
    inside_votes = 0
    for ray_dir in (Vector((0.0, 0.0, 1.0)), Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0))):
        hits = 0
        origin = pt + ray_dir * 1e-5
        while True:
            h_loc, _, _, _ = bvh.ray_cast(origin, ray_dir, 5.0)
            if h_loc is None:
                break
            hits += 1
            origin = h_loc + ray_dir * 1e-4
        if (hits % 2) == 1:
            inside_votes += 1
    return inside_votes >= 2, round(signed_dist * 1000.0, 3)


def main() -> None:
    _ensure_d_temp()
    bpy.ops.wm.open_mainfile(filepath=str(RIGGED_BLEND))

    ctrl_rig = bpy.data.objects["Nritya_Control_Rig"]
    exp_rig = bpy.data.objects["Nritya_Export_Skeleton"]
    body = bpy.data.objects["HumanBody_Production"]
    eye_l = bpy.data.objects["Eye_L"]
    eye_r = bpy.data.objects["Eye_R"]

    orig_man = json.loads(ORIG_MANIFEST.read_text(encoding="utf-8"))
    cand_man = json.loads(CAND_MANIFEST.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))

    orig_names = [e["blender_deform_bone"] for e in orig_man["bones"]]
    orig_parent_map = {e["blender_deform_bone"]: e["parent_deform_bone"] for e in orig_man["bones"]}
    exp_names = [b.name for b in exp_rig.data.bones]

    # 1. Structure, flags, matrix validity, B-Bones
    dup_names = len(exp_names) - len(set(exp_names))
    missing_bones = sorted(set(orig_names) - set(exp_names))
    extra_bones = sorted(set(exp_names) - set(orig_names))
    helper_bones_in_export = [
        b.name for b in exp_rig.data.bones
        if not b.name.startswith("DEF-") or not b.use_deform
    ]
    bbone_gt1_exp = [b.name for b in exp_rig.data.bones if int(b.bbone_segments) > 1]
    bbone_gt1_ctrl = [
        b.name for b in ctrl_rig.data.bones
        if b.name.startswith("DEF-") and int(b.bbone_segments) > 1
    ]

    invalid_matrices: list[dict[str, Any]] = []
    short_bones: list[dict[str, Any]] = []
    hierarchy_breaks: list[dict[str, Any]] = []
    disconnected_chain_gaps: list[dict[str, Any]] = []

    contiguous_children = {
        "DEF-spine.001", "DEF-spine.002", "DEF-spine.003", "DEF-spine.004", "DEF-spine.005", "DEF-spine.006",
        "DEF-thigh.L.001", "DEF-shin.L", "DEF-shin.L.001", "DEF-foot.L", "DEF-toe.L",
        "DEF-thigh.R.001", "DEF-shin.R", "DEF-shin.R.001", "DEF-foot.R", "DEF-toe.R",
        "DEF-shoulder.L", "DEF-upper_arm.L", "DEF-upper_arm.L.001", "DEF-forearm.L", "DEF-forearm.L.001", "DEF-hand.L",
        "DEF-shoulder.R", "DEF-upper_arm.R", "DEF-upper_arm.R.001", "DEF-forearm.R", "DEF-forearm.R.001", "DEF-hand.R",
    }
    for s in ("L", "R"):
        for fn in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
            for seg in ("02", "03"):
                contiguous_children.add(f"DEF-{fn}.{seg}.{s}")

    # Snapshot transforms before entering EDIT mode
    exp_bones_snap = {}
    for b in exp_rig.data.bones:
        m3 = b.matrix_local.to_3x3()
        det = float(m3.determinant())
        cols_ortho_err = max(
            abs(float(m3.col[0].length) - 1.0),
            abs(float(m3.col[1].length) - 1.0),
            abs(float(m3.col[2].length) - 1.0),
            abs(float(m3.col[0].dot(m3.col[1]))),
            abs(float(m3.col[1].dot(m3.col[2]))),
            abs(float(m3.col[0].dot(m3.col[2]))),
        )
        has_nan = any(not math.isfinite(x) for row in b.matrix_local for x in row)
        if abs(det - 1.0) > 1e-4 or cols_ortho_err > 1e-4 or has_nan:
            invalid_matrices.append({"bone": b.name, "det": det, "ortho_err": cols_ortho_err})
        if float(b.length) < 0.005:
            short_bones.append({"bone": b.name, "length_m": float(b.length)})
        par_name = b.parent.name if b.parent else None
        if par_name != orig_parent_map.get(b.name):
            hierarchy_breaks.append({"bone": b.name, "actual": par_name, "expected": orig_parent_map.get(b.name)})
        if b.name in contiguous_children and b.parent is not None and b.name not in ("DEF-shoulder.L", "DEF-shoulder.R"):
            gap_mm = float((b.head_local - b.parent.tail_local).length) * 1000.0
            if gap_mm > 0.05:
                disconnected_chain_gaps.append({"bone": b.name, "parent": par_name, "gap_mm": round(gap_mm, 4)})
        exp_bones_snap[b.name] = {
            "head": b.head_local.copy(),
            "tail": b.tail_local.copy(),
            "length": float(b.length),
            "matrix_local": b.matrix_local.copy(),
            "parent": par_name,
        }

    # Edit mode rolls on Export Skeleton + Control Rig FK
    bpy.context.view_layer.objects.active = exp_rig
    bpy.ops.object.mode_set(mode="EDIT")
    exp_rolls = {b.name: round(math.degrees(float(b.roll)), 4) for b in exp_rig.data.edit_bones}
    bpy.ops.object.mode_set(mode="OBJECT")

    # 2. Rest Pose Tracking Parity (Control Rig DEF-* vs Export Skeleton DEF-*)
    bpy.context.view_layer.update()
    max_track_pos_err_mm = 0.0
    max_track_rot_err_deg = 0.0
    for bname in exp_names:
        pb_c = ctrl_rig.pose.bones[bname]
        pb_e = exp_rig.pose.bones[bname]
        dp_mm = float((pb_c.matrix.translation - pb_e.matrix.translation).length) * 1000.0
        q_c = pb_c.matrix.to_quaternion()
        q_e = pb_e.matrix.to_quaternion()
        if q_c.dot(q_e) < 0.0:
            q_e = -q_e
        dang_deg = math.degrees(q_c.rotation_difference(q_e).angle)
        max_track_pos_err_mm = max(max_track_pos_err_mm, dp_mm)
        max_track_rot_err_deg = max(max_track_rot_err_deg, dang_deg)

    # 3. Bilateral Symmetry Check (pos <= 0.05 mm, roll mirror, axis mirror)
    sym_errors: list[dict[str, Any]] = []
    max_sym_mm = 0.0
    max_roll_sym_deg = 0.0
    for bname in exp_names:
        if not (bname.endswith(".L") or ".L." in bname):
            continue
        rname = bname.replace(".L", ".R")
        bl, br = exp_bones_snap[bname], exp_bones_snap[rname]
        mh = Vector((-bl["head"].x, bl["head"].y, bl["head"].z))
        mt = Vector((-bl["tail"].x, bl["tail"].y, bl["tail"].z))
        dh = float((mh - br["head"]).length) * 1000.0
        dt = float((mt - br["tail"]).length) * 1000.0
        max_sym_mm = max(max_sym_mm, dh, dt)
        rl, rr = exp_rolls[bname], exp_rolls[rname]
        # Note +-180 wrap equivalence
        r_sum_wrap = abs(((rl + rr + 180.0) % 360.0) - 180.0)
        max_roll_sym_deg = max(max_roll_sym_deg, r_sum_wrap)
        if max(dh, dt) > 0.05 or r_sum_wrap > 0.05:
            sym_errors.append({
                "bone_L": bname, "bone_R": rname,
                "head_err_mm": round(dh, 4), "tail_err_mm": round(dt, 4),
                "roll_sum_err_deg": round(r_sum_wrap, 4),
            })

    # 4. Joint Orientation & Roll Comparison against Phase 2 Baseline
    key_pairs = [
        ("DEF-forearm.L", "DEF-forearm.L.001"),
        ("DEF-forearm.L.001", "DEF-hand.L"),
        ("DEF-forearm.R", "DEF-forearm.R.001"),
        ("DEF-forearm.R.001", "DEF-hand.R"),
        ("DEF-upper_arm.L", "DEF-upper_arm.L.001"),
        ("DEF-upper_arm.L.001", "DEF-forearm.L"),
        ("DEF-upper_arm.R", "DEF-upper_arm.R.001"),
        ("DEF-upper_arm.R.001", "DEF-forearm.R"),
        ("DEF-shoulder.L", "DEF-upper_arm.L"),
        ("DEF-shoulder.R", "DEF-upper_arm.R"),
        ("DEF-thigh.L", "DEF-thigh.L.001"),
        ("DEF-thigh.L.001", "DEF-shin.L"),
        ("DEF-shin.L", "DEF-shin.L.001"),
        ("DEF-shin.L.001", "DEF-foot.L"),
        ("DEF-foot.L", "DEF-toe.L"),
        ("DEF-thigh.R", "DEF-thigh.R.001"),
        ("DEF-thigh.R.001", "DEF-shin.R"),
        ("DEF-shin.R", "DEF-shin.R.001"),
        ("DEF-shin.R.001", "DEF-foot.R"),
        ("DEF-foot.R", "DEF-toe.R"),
        ("DEF-spine", "DEF-spine.001"),
        ("DEF-spine.003", "DEF-spine.004"),
        ("DEF-spine.005", "DEF-spine.006"),
    ]
    p2_trans_map = {
        (t["parent"], t["child"]): t["local_x_twist_offset_deg"]
        for t in baseline["phase2_rig_baseline"]["key_transitions"]
    }
    transitions_cmp: list[dict[str, Any]] = []
    for pn, cn in key_pairs:
        tw_p3 = _twist_offset_deg(exp_bones_snap[pn]["matrix_local"], exp_bones_snap[cn]["matrix_local"])
        transitions_cmp.append({
            "parent": pn,
            "child": cn,
            "phase2_twist_offset_deg": p2_trans_map.get((pn, cn)),
            "phase3_twist_offset_deg": tw_p3,
            "parent_roll_deg": exp_rolls[pn],
            "child_roll_deg": exp_rolls[cn],
        })

    # Also check finger sequential phalanx hinge alignment
    finger_hinge_max_err_deg = 0.0
    for s in ("L", "R"):
        for fn in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
            for pa, pb_n in (("01", "02"), ("02", "03")):
                tw = abs(_twist_offset_deg(
                    exp_bones_snap[f"DEF-{fn}.{pa}.{s}"]["matrix_local"],
                    exp_bones_snap[f"DEF-{fn}.{pb_n}.{s}"]["matrix_local"],
                ))
                finger_hinge_max_err_deg = max(finger_hinge_max_err_deg, tw)

    # Coordinate frame drift summary vs Phase 2 across all 75 bones
    p2_bones_map = {b["name"]: b for b in baseline["phase2_rig_baseline"]["bones_summary"]}
    frame_changes: list[dict[str, Any]] = []
    for bname in exp_names:
        p2b = p2_bones_map[bname]
        p3s = exp_bones_snap[bname]
        dh_mm = float((p3s["head"] - Vector(p2b["head_m"])).length) * 1000.0
        dt_mm = float((p3s["tail"] - Vector(p2b["tail_m"])).length) * 1000.0
        ang_y = math.degrees(Vector(p2b["local_y_world"]).angle(p3s["matrix_local"].col[1].to_3d().normalized(), 0.0))
        ang_x = math.degrees(Vector(p2b["local_x_world"]).angle(p3s["matrix_local"].col[0].to_3d().normalized(), 0.0))
        if max(dh_mm, dt_mm) > 0.1 or max(ang_x, ang_y) > 0.1:
            frame_changes.append({
                "bone": bname,
                "head_shift_mm": round(dh_mm, 3),
                "tail_shift_mm": round(dt_mm, 3),
                "axis_y_delta_deg": round(ang_y, 3),
                "axis_x_delta_deg": round(ang_x, 3),
                "phase2_roll_deg": p2b["edit_roll_deg"],
                "phase3_roll_deg": exp_rolls[bname],
            })

    # 5. Anatomical Body Pivot Containment Check on Phase 3A HumanBody_Production + Eyes
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    bvh_body = BVHTree.FromObject(body, deps)
    outside_body_heads: list[dict[str, Any]] = []
    for bname in exp_names:
        if bname.startswith("DEF-eye."):
            e_obj = eye_l if bname.endswith(".L") else eye_r
            ec = Vector(np.mean([[v.co.x, v.co.y, v.co.z] for v in e_obj.data.vertices], axis=0).tolist())
            eye_off_mm = float((exp_bones_snap[bname]["head"] - ec).length) * 1000.0
            if eye_off_mm > 0.05:
                outside_body_heads.append({"bone": bname, "eye_centroid_err_mm": round(eye_off_mm, 4)})
            continue
        inside, dist_mm = _is_point_inside_mesh(bvh_body, exp_bones_snap[bname]["head"])
        if not inside and dist_mm > 1.5:
            outside_body_heads.append({"bone": bname, "surface_dist_mm": dist_mm})

    # 6. Build exact Stage D report & check classifications
    roots = [bname for bname, v in exp_bones_snap.items() if v["parent"] is None]
    wrist_twist_L = next(t["phase3_twist_offset_deg"] for t in transitions_cmp if t["child"] == "DEF-hand.L")
    wrist_twist_R = next(t["phase3_twist_offset_deg"] for t in transitions_cmp if t["child"] == "DEF-hand.R")

    checks = {
        "export_deform_bone_count_eq_75": "PASS" if len(exp_names) == 75 and len(missing_bones) == 0 and len(extra_bones) == 0 else "FAIL",
        "zero_duplicate_bone_names": "PASS" if dup_names == 0 else "FAIL",
        "zero_helper_bones_in_export_armature": "PASS" if len(helper_bones_in_export) == 0 else "FAIL",
        "zero_bbone_segments_gt_1": "PASS" if len(bbone_gt1_exp) == 0 and len(bbone_gt1_ctrl) == 0 else "FAIL",
        "single_root_connected_hierarchy": "PASS" if roots == ["DEF-spine"] and len(hierarchy_breaks) == 0 and len(disconnected_chain_gaps) == 0 else "FAIL",
        "zero_invalid_matrices_or_tiny_bones": "PASS" if len(invalid_matrices) == 0 and len(short_bones) == 0 else "FAIL",
        "bilateral_symmetry_le_0_05mm": "PASS" if max_sym_mm <= 0.05 and max_roll_sym_deg <= 0.05 else "FAIL",
        "wrist_roll_alignment_corrected": "PASS" if max(abs(wrist_twist_L), abs(wrist_twist_R)) < 0.05 else "FAIL",
        "control_to_export_rest_tracking_parity": "PASS" if max_track_pos_err_mm < 0.05 and max_track_rot_err_deg < 0.05 else "FAIL",
        "anatomical_pivots_inside_phase3a_body": "PASS" if len(outside_body_heads) == 0 else "FAIL",
        "preserve_volume_false_contract": "PASS" if "use_deform_preserve_volume=False" in cand_man["export_rule"] else "FAIL",
    }

    report = {
        "schema_version": "1.0",
        "phase": "Stage D Bone Orientation & Rest-Pose Validation",
        "rig_file": str(RIGGED_BLEND.relative_to(ROOT)),
        "export_skeleton_name": exp_rig.name,
        "control_rig_name": ctrl_rig.name,
        "checks": checks,
        "summary": {
            "export_bone_count": len(exp_names),
            "control_rig_total_bones": len(ctrl_rig.data.bones),
            "duplicate_names": dup_names,
            "missing_bones": missing_bones,
            "extra_bones": extra_bones,
            "helper_bones_in_export": helper_bones_in_export,
            "bbone_segments_gt1_export": bbone_gt1_exp,
            "bbone_segments_gt1_control_def": bbone_gt1_ctrl,
            "roots": roots,
            "hierarchy_breaks": hierarchy_breaks,
            "disconnected_chain_gaps": disconnected_chain_gaps,
            "invalid_matrices": invalid_matrices,
            "short_bones": short_bones,
            "max_symmetry_pos_err_mm": round(max_sym_mm, 5),
            "max_symmetry_roll_err_deg": round(max_roll_sym_deg, 5),
            "finger_phalanx_hinge_max_twist_deg": round(finger_hinge_max_err_deg, 3),
            "rest_tracking_max_pos_err_mm": round(max_track_pos_err_mm, 5),
            "rest_tracking_max_rot_err_deg": round(max_track_rot_err_deg, 5),
            "outside_body_pivots": outside_body_heads,
            "armature_world_matrix_identity": (exp_rig.matrix_world == Matrix.Identity(4) and ctrl_rig.matrix_world == Matrix.Identity(4)),
        },
        "transitions_phase2_vs_phase3b": transitions_cmp,
        "coordinate_frame_deltas_vs_phase2": frame_changes,
    }
    OUT_VALIDATION.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PHASE3_VALIDATE_RIG_OK:", json.dumps({
        "checks": checks,
        "roots": roots,
        "bbone_gt1": len(bbone_gt1_exp) + len(bbone_gt1_ctrl),
        "sym_mm": report["summary"]["max_symmetry_pos_err_mm"],
        "wrist_twists_deg": {"L": wrist_twist_L, "R": wrist_twist_R},
        "frame_deltas_count": len(frame_changes),
        "outside_pivots": outside_body_heads,
    }, indent=2))


if __name__ == "__main__":
    main()
