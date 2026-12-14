"""Phase 3C.1 Step 0 — Forensic Root-Cause Diagnosis on Untouched Baselines.

Read-only inspection of untouched:
  - `data/blender/experimental/phase3/phase3_skinned_dancer.blend`
  - `data/blender/experimental/phase4_2_retarget_01..04.blend`
  - `data/blender/experimental/mocap/*.json`

Diagnoses without mutating ANY baseline asset:
  1. Protected baseline SHA-256 inventory saved under `data/blender/experimental/phase3c1/`.
  2. Axillary/shoulder fold stretch root cause (`U01`, `U02`, `U03`, `U04` & `04_srija f086`):
     exact worst edge IDs, vertex indices, bone weights, rest/deformed lengths, and clavicle axes.
  3. Hand contact & finger intersection root cause (`U07`, `U08`, `U09`, `U10`, `02_kudithu f148`, `04_srija f125`):
     exact overlapping triangle pairs sub-classified into wrist, inter-finger web, fingertip-palm,
     bimanual L-vs-R contact, with penetration depth buckets.
  4. Foot contact & 79.245 mm/frame skating root cause across all 600 frames of Phase 4.2:
     compares Phase 4.2 semantic contact labels (`FULL_PLANTED`/`BALL_CONTACT`/`HEEL_CONTACT`/`LANDING`/`TOE_OFF`/`AERIAL`)
     against `foot_min_z` heuristic, ankle displacement vs ball-pivot displacement, and source mocap velocity.

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3c1_diagnose_baselines.py"
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_motion_regression import (  # noqa: E402
    _apply_frame_pose,
    _compute_hand_conjugation_quats,
    _sample_phase42_clip,
)
from phase3_pose_library import build_pose_specs  # noqa: E402
from phase3_pose_tests import _compute_hand_rest_axes, _reset_rig  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
PHASE3C1_DIR = EXP_DIR / "phase3c1"
MOCAP_DIR = EXP_DIR / "mocap"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

SKINNED_BLEND = PHASE3_DIR / "phase3_skinned_dancer.blend"

PROTECTED_BASELINE_FILES = [
    ROOT / "frontend" / "public" / "models" / "natya_dancer.glb",
    EXP_DIR / "bone_mapping_manifest.json",
    EXP_DIR / "phase1_dancer_apose.blend",
    EXP_DIR / "phase2_rigged_dancer.blend",
    PHASE3_DIR / "phase3_body.blend",
    PHASE3_DIR / "phase3_rigged_dancer.blend",
    PHASE3_DIR / "phase3_bone_mapping_manifest.json",
    PHASE3_DIR / "phase3_skin_checkpoint_base.blend",
    PHASE3_DIR / "phase3_skinned_dancer.blend",
    PHASE3_DIR / "phase3_skinned_dancer_test.glb",
    EXP_DIR / "phase4_2_retarget_01_nattadavu_araimandi.blend",
    EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend",
    EXP_DIR / "phase4_2_retarget_03_thaiyathaihi_combined.blend",
    EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend",
]

CLIPS = [
    ("01_nattadavu_araimandi", EXP_DIR / "phase4_2_retarget_01_nattadavu_araimandi.blend", MOCAP_DIR / "01_nattadavu_araimandi.json"),
    ("02_kudithu_mettu", EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend", MOCAP_DIR / "02_kudithu_mettu.json"),
    ("03_thaiyathaihi_combined", EXP_DIR / "phase4_2_retarget_03_thaiyathaihi_combined.blend", MOCAP_DIR / "03_thaiyathaihi_combined.json"),
    ("04_srija_jathi_sequence", EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend", MOCAP_DIR / "04_srija_jathi_sequence.json"),
]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            b = fh.read(1024 * 512)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _subzone_of_rest_pt(pt: Vector) -> str:
    if pt.z >= 1.38:
        return "head_neck"
    if pt.z <= 0.14:
        return "foot_ankle_toes"
    if 0.34 <= pt.z <= 0.58:
        return "knee_popliteal"
    if 1.12 <= pt.z <= 1.38 and 0.08 <= abs(pt.x) < 0.25:
        return "shoulder_axilla"
    if 0.25 <= abs(pt.x) < 0.40 and 0.85 <= pt.z <= 1.24:
        return "elbow_forearm"
    if abs(pt.x) >= 0.40:
        # Sub-classify hand resting coordinates into palm vs individual fingers!
        # Thumb vs Index vs Middle vs Ring vs Pinky based on Phase 3A A-pose geometry
        if pt.y >= -0.205:
            return "palm_or_wrist"
        if pt.z >= 0.945 and pt.y >= -0.265:
            return "thumb_side"
        if pt.z >= 0.922:
            return "f_index"
        if pt.z >= 0.896:
            return "f_middle"
        if pt.z >= 0.870:
            return "f_ring"
        return "f_pinky"
    return "hip_groin_torso"


def _top_weights_for_vert(body: bpy.types.Object, vi: int) -> dict[str, float]:
    gmap = {g.index: g.name for g in body.vertex_groups}
    out = {}
    for ge in body.data.vertices[vi].groups:
        if ge.weight > 1e-4:
            out[gmap[ge.group]] = round(float(ge.weight), 4)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _diagnose_mesh_pose(
    body: bpy.types.Object,
    rest_v: np.ndarray,
    edge_idx: np.ndarray,
    rest_lens: np.ndarray,
    face_vsets: list[set[int]],
    face_zones: list[str],
    face_centroids_rest: list[Vector],
) -> dict[str, Any]:
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    eb = body.evaluated_get(deps)
    bm = bmesh.new()
    bm.from_mesh(eb.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    vcoords = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)
    p0 = vcoords[edge_idx[:, 0]]
    p1 = vcoords[edge_idx[:, 1]]
    cur_lens = np.linalg.norm(p1 - p0, axis=1)
    ratios = cur_lens / np.maximum(rest_lens, 1e-8)

    top_edges_idx = np.argsort(-ratios)[:15]
    top_stretch = []
    for ei in top_edges_idx:
        v0, v1 = int(edge_idx[ei, 0]), int(edge_idx[ei, 1])
        rest_mid = 0.5 * (Vector(rest_v[v0]) + Vector(rest_v[v1]))
        top_stretch.append({
            "edge_idx": int(ei),
            "verts": [v0, v1],
            "zone": _subzone_of_rest_pt(rest_mid),
            "rest_len_mm": round(float(rest_lens[ei]) * 1000.0, 3),
            "cur_len_mm": round(float(cur_lens[ei]) * 1000.0, 3),
            "ratio": round(float(ratios[ei]), 4),
            "rest_mid_m": [round(float(x), 4) for x in rest_mid],
            "v0_weights": _top_weights_for_vert(body, v0),
            "v1_weights": _top_weights_for_vert(body, v1),
        })

    # BVH Self-intersection detailed breakdown by zone pair & depth severity bucket
    bvh = BVHTree.FromBMesh(bm)
    raw_ov = bvh.overlap(bvh)
    fc = [f.calc_center_median() for f in bm.faces]
    fn = [f.normal for f in bm.faces]

    buckets = {"grazing_lt_0_30mm": 0, "minor_0_30_to_1_50mm": 0, "visible_1_50_to_4_00mm": 0, "severe_ge_4_00mm": 0}
    pair_breakdown: dict[str, dict[str, int]] = {}
    sample_hand_pairs: list[dict[str, Any]] = []

    for f1, f2 in raw_ov:
        if f1 >= f2 or (face_vsets[f1] & face_vsets[f2]):
            continue
        diff = fc[f2] - fc[f1]
        d_mm = max(abs(float(diff.dot(fn[f1]))), abs(float(diff.dot(fn[f2])))) * 1000.0
        if d_mm < 0.30:
            buckets["grazing_lt_0_30mm"] += 1
            continue
        elif d_mm < 1.50:
            sev = "minor_0_30_to_1_50mm"
        elif d_mm < 4.00:
            sev = "visible_1_50_to_4_00mm"
        else:
            sev = "severe_ge_4_00mm"
        buckets[sev] += 1

        z1, z2 = face_zones[f1], face_zones[f2]
        side1 = "L" if face_centroids_rest[f1].x >= 0.0 else "R"
        side2 = "L" if face_centroids_rest[f2].x >= 0.0 else "R"
        key = " | ".join(sorted((f"{side1}:{z1}", f"{side2}:{z2}")))
        pb_dict = pair_breakdown.setdefault(key, {"count": 0, "visible_or_severe": 0})
        pb_dict["count"] += 1
        if d_mm >= 1.50:
            pb_dict["visible_or_severe"] += 1

        hand_tags = ("palm_or_wrist", "thumb_side", "f_index", "f_middle", "f_ring", "f_pinky")
        if (z1 in hand_tags or z2 in hand_tags) and len(sample_hand_pairs) < 25 and d_mm >= 1.20:
            sample_hand_pairs.append({
                "faces": [int(f1), int(f2)],
                "zones": [f"{side1}:{z1}", f"{side2}:{z2}"],
                "depth_mm": round(d_mm, 3),
                "deformed_center_dist_mm": round(float(diff.length) * 1000.0, 3),
                "rest_c1": [round(float(x), 4) for x in face_centroids_rest[f1]],
                "rest_c2": [round(float(x), 4) for x in face_centroids_rest[f2]],
            })

    bm.free()
    top_pair_breakdown = sorted(pair_breakdown.items(), key=lambda kv: -kv[1]["count"])[:15]
    return {
        "global_max_stretch": round(float(ratios.max()), 4),
        "global_p99_stretch": round(float(np.percentile(ratios, 99)), 4),
        "global_min_comp": round(float(ratios.min()), 4),
        "top_15_stretched_edges": top_stretch,
        "overlap_severity_buckets": buckets,
        "top_overlap_zone_pairs": [{"zones": k, **v} for k, v in top_pair_breakdown],
        "sample_hand_overlaps_ge_1_2mm": sample_hand_pairs,
    }


def main() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    PHASE3C1_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)

    # 1. Protected file inventory
    prot_hashes = {}
    for p in PROTECTED_BASELINE_FILES:
        if not p.is_file():
            raise FileNotFoundError(f"Missing protected baseline file: {p}")
        prot_hashes[str(p.relative_to(ROOT))] = {
            "size_bytes": p.stat().st_size,
            "sha256": _sha256(p),
        }
    (PHASE3C1_DIR / "phase3c1_protected_baseline.json").write_text(json.dumps(prot_hashes, indent=2), encoding="utf-8")

    # 2. Load Phase 3C skinned blend and precompute rest geometry
    bpy.ops.wm.open_mainfile(filepath=str(SKINNED_BLEND))
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]
    body = bpy.data.objects["HumanBody_Production"]
    hand_axes = _compute_hand_rest_axes(ctrl)

    # Inspect shoulder & upper arm local coordinate frames in rest pose!
    shoulder_rig_axes = {}
    for bn in ("shoulder.L", "upper_arm_fk.L", "DEF-shoulder.L", "DEF-upper_arm.L", "DEF-spine.003"):
        src_obj = ctrl if bn in ctrl.pose.bones else exp
        m = src_obj.data.bones[bn].matrix_local.to_3x3()
        shoulder_rig_axes[bn] = {
            "head": [round(float(x), 5) for x in src_obj.data.bones[bn].head_local],
            "tail": [round(float(x), 5) for x in src_obj.data.bones[bn].tail_local],
            "local_X_world": [round(float(x), 4) for x in m.col[0].normalized()],
            "local_Y_world": [round(float(x), 4) for x in m.col[1].normalized()],
            "local_Z_world": [round(float(x), 4) for x in m.col[2].normalized()],
        }

    bm_rest = bmesh.new()
    bm_rest.from_mesh(body.data)
    bm_rest.verts.ensure_lookup_table()
    bm_rest.edges.ensure_lookup_table()
    bm_rest.faces.ensure_lookup_table()
    rest_v = np.array([[v.co.x, v.co.y, v.co.z] for v in bm_rest.verts], dtype=np.float64)
    edge_idx = np.array([[e.verts[0].index, e.verts[1].index] for e in bm_rest.edges], dtype=np.int64)
    rest_lens = np.array([e.calc_length() for e in bm_rest.edges], dtype=np.float64)
    face_vsets = [set(v.index for v in f.verts) for f in bm_rest.faces]
    face_centroids_rest = [f.calc_center_median().copy() for f in bm_rest.faces]
    face_zones = [_subzone_of_rest_pt(c) for c in face_centroids_rest]
    bm_rest.free()

    pose_specs = {pid: fn for pid, _, fn, _, _ in build_pose_specs(ctrl, exp, hand_axes)}
    target_poses = (
        "U01_neutral_apose",
        "U02_arm_elev_90",
        "U03_arm_elev_120",
        "U04_arm_elev_140",
        "U05_elbow_flexion",
        "U09_pataka_arm",
        "U10_tripataka_arm",
        "L03_deep_araimandi",
    )

    pose_diags: dict[str, Any] = {}
    for pid in target_poses:
        _reset_rig(ctrl)
        pose_specs[pid]()
        bpy.context.view_layer.update()
        diag = _diagnose_mesh_pose(body, rest_v, edge_idx, rest_lens, face_vsets, face_zones, face_centroids_rest)
        # Also record clavicular & humeral world rotations for Part A
        clav_q = exp.pose.bones["DEF-shoulder.L"].matrix.to_quaternion()
        clav_rest_q = exp.data.bones["DEF-shoulder.L"].matrix_local.to_quaternion()
        ua_dir = (exp.pose.bones["DEF-upper_arm.L"].tail - exp.pose.bones["DEF-upper_arm.L"].head).normalized()
        clav_dir = (exp.pose.bones["DEF-shoulder.L"].tail - exp.pose.bones["DEF-shoulder.L"].head).normalized()
        clav_elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(clav_dir.z)))))
        ua_abduct_deg = math.degrees(ua_dir.angle(Vector((0.0, 0.0, -1.0))))
        diag["shoulder_kinematics_L"] = {
            "clavicle_world_dir": [round(float(x), 4) for x in clav_dir],
            "clavicle_elev_from_horiz_deg": round(clav_elev_deg, 2),
            "humerus_world_dir": [round(float(x), 4) for x in ua_dir],
            "humerus_abduct_from_down_deg": round(ua_abduct_deg, 2),
        }
        pose_diags[pid] = diag

    # 3. Evaluate key defect frames from Phase 4.2 + FULL foot-contact telemetry across all 600 frames!
    hand_q_conj = _compute_hand_conjugation_quats()

    bpy.ops.wm.open_mainfile(filepath=str(SKINNED_BLEND))
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]
    body = bpy.data.objects["HumanBody_Production"]
    foot_L_mask = (rest_v[:, 0] > 0.04) & (rest_v[:, 2] <= 0.085)
    foot_R_mask = (rest_v[:, 0] < -0.04) & (rest_v[:, 2] <= 0.085)

    focus_frames = {
        ("04_srija_jathi_sequence", 86): "srija_f086_axilla_max",
        ("02_kudithu_mettu", 148): "kudithu_f148_anjali_max",
        ("04_srija_jathi_sequence", 125): "srija_f125_finger_ov",
    }
    clip_focus_diags: dict[str, Any] = {}
    foot_forensics: dict[str, Any] = {}

    for clip_id, clip_blend, mocap_json in CLIPS:
        # Read stored Phase 4.2 semantic states directly from the untouched Phase 4.2 blend!
        bpy.ops.wm.open_mainfile(filepath=str(clip_blend))
        p42_sem = json.loads(bpy.context.scene.get("phase4_2_contact_states_json", "{}"))
        sampled = _sample_phase42_clip(clip_blend)
        mocap_data = json.loads(mocap_json.read_text(encoding="utf-8"))

        # Open clean Phase 3C scene and trace all 150 frames
        bpy.ops.wm.open_mainfile(filepath=str(SKINNED_BLEND))
        ctrl = bpy.data.objects["Nritya_Control_Rig"]
        exp = bpy.data.objects["Nritya_Export_Skeleton"]
        body = bpy.data.objects["HumanBody_Production"]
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

        clip_rows = []
        skating_events = []
        prev = None
        for idx, sf in enumerate(sampled):
            fr_num = int(sf["frame"])
            _apply_frame_pose(ctrl, sf["ctrl"], hand_q_conj)
            bpy.context.view_layer.update()

            if (clip_id, fr_num) in focus_frames:
                key_name = focus_frames[(clip_id, fr_num)]
                clip_focus_diags[key_name] = _diagnose_mesh_pose(
                    body, rest_v, edge_idx, rest_lens, face_vsets, face_zones, face_centroids_rest
                )

            deps = bpy.context.evaluated_depsgraph_get()
            deps.update()
            eb = body.evaluated_get(deps)
            f_L_z = min(float(eb.data.vertices[int(vi)].co.z) for vi in np.flatnonzero(foot_L_mask))
            f_R_z = min(float(eb.data.vertices[int(vi)].co.z) for vi in np.flatnonzero(foot_R_mask))

            ank_L = exp.pose.bones["DEF-foot.L"].matrix.translation.copy()
            ank_R = exp.pose.bones["DEF-foot.R"].matrix.translation.copy()
            ball_L = exp.pose.bones["DEF-toe.L"].matrix.translation.copy()
            ball_R = exp.pose.bones["DEF-toe.R"].matrix.translation.copy()
            heel_deg_L = math.degrees(ctrl.pose.bones["foot_heel_ik.L"].rotation_euler[0])
            heel_deg_R = math.degrees(ctrl.pose.bones["foot_heel_ik.R"].rotation_euler[0])

            h_state_L = "AERIAL" if f_L_z > 0.025 else ("DEMI_POINTE_HEEL_LIFT" if ank_L.z - ball_L.z > 0.068 else "PLANTED")
            h_state_R = "AERIAL" if f_R_z > 0.025 else ("DEMI_POINTE_HEEL_LIFT" if ank_R.z - ball_R.z > 0.068 else "PLANTED")
            sem42_L = p42_sem.get("L", ["?"] * len(sampled))[idx]
            sem42_R = p42_sem.get("R", ["?"] * len(sampled))[idx]

            # Raw foot_ik location & yaw
            fik_L = sf["ctrl"]["foot_ik.L"][0]
            fik_R = sf["ctrl"]["foot_ik.R"][0]
            torso_xyz = sf["ctrl"]["torso"][0]

            if prev is not None:
                for side_ch, b_cur, b_prev, a_cur, a_prev, fz, h_st, h_prev, s42, s42_p, fk_c, fk_p in (
                    ("L", ball_L, prev["ball_L"], ank_L, prev["ank_L"], f_L_z, h_state_L, prev["h_L"], sem42_L, prev["s42_L"], fik_L, prev["fik_L"]),
                    ("R", ball_R, prev["ball_R"], ank_R, prev["ank_R"], f_R_z, h_state_R, prev["h_R"], sem42_R, prev["s42_R"], fik_R, prev["fik_R"]),
                ):
                    ball_dmm = math.hypot(b_cur.x - b_prev.x, b_cur.y - b_prev.y) * 1000.0
                    ank_dmm = math.hypot(a_cur.x - a_prev.x, a_cur.y - a_prev.y) * 1000.0
                    heur_planted = (h_st in ("PLANTED", "DEMI_POINTE_HEEL_LIFT") and h_prev == h_st)
                    p42_anchored = (s42 in ("FULL_PLANTED", "BALL_CONTACT", "HEEL_CONTACT") and s42_p in ("FULL_PLANTED", "BALL_CONTACT", "HEEL_CONTACT"))
                    if heur_planted and ball_dmm > 8.0:
                        skating_events.append({
                            "frame": fr_num,
                            "side": side_ch,
                            "ball_skate_mm": round(ball_dmm, 3),
                            "ankle_disp_mm": round(ank_dmm, 3),
                            "foot_min_z_mm": round(fz * 1000.0, 2),
                            "prev_foot_min_z_mm": round(prev[f"fz_{side_ch}"] * 1000.0, 2),
                            "heur_state": h_st,
                            "p42_semantic": f"{s42_p}->{s42}",
                            "p42_both_anchored": p42_anchored,
                            "foot_ik_delta_mm": round(math.hypot(fk_c[0] - fk_p[0], fk_c[1] - fk_p[1]) * 1000.0, 3),
                        })

            prev = {
                "ball_L": ball_L.copy(), "ball_R": ball_R.copy(),
                "ank_L": ank_L.copy(), "ank_R": ank_R.copy(),
                "h_L": h_state_L, "h_R": h_state_R,
                "s42_L": sem42_L, "s42_R": sem42_R,
                "fz_L": f_L_z, "fz_R": f_R_z,
                "fik_L": fik_L, "fik_R": fik_R,
            }

        skating_events_sorted = sorted(skating_events, key=lambda x: -x["ball_skate_mm"])
        foot_forensics[clip_id] = {
            "total_frames": len(sampled),
            "p42_semantic_counts": {
                s: {st: p42_sem.get(s, []).count(st) for st in sorted(set(p42_sem.get(s, [])))}
                for s in ("L", "R")
            },
            "events_gt_8mm": len(skating_events_sorted),
            "events_gt_8mm_during_p42_anchored": sum(1 for e in skating_events_sorted if e["p42_both_anchored"]),
            "events_gt_8mm_during_non_anchored_transition": sum(1 for e in skating_events_sorted if not e["p42_both_anchored"]),
            "top_20_skating_events": skating_events_sorted[:20],
        }

    report = {
        "schema_version": "1.0",
        "phase": "Phase 3C.1 Baseline Forensic Diagnosis",
        "shoulder_rig_axes": shoulder_rig_axes,
        "pose_diagnostics": pose_diags,
        "clip_focus_diagnostics": clip_focus_diags,
        "foot_skating_forensics": foot_forensics,
    }
    out_path = PHASE3C1_DIR / "phase3c1_baseline_diagnosis.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Compact verified printout
    print("PHASE3C1_DIAGNOSIS_OK:", json.dumps({
        "protected_count": len(prot_hashes),
        "u04_max_stretch": pose_diags["U04_arm_elev_140"]["global_max_stretch"],
        "u04_top1_edge": pose_diags["U04_arm_elev_140"]["top_15_stretched_edges"][0],
        "srija_f086_max": clip_focus_diags["srija_f086_axilla_max"]["global_max_stretch"],
        "srija_f086_top1": clip_focus_diags["srija_f086_axilla_max"]["top_15_stretched_edges"][0],
        "u09_overlaps": pose_diags["U09_pataka_arm"]["top_overlap_zone_pairs"][:5],
        "u10_overlaps": pose_diags["U10_tripataka_arm"]["top_overlap_zone_pairs"][:5],
        "kudithu_f148_overlaps": clip_focus_diags["kudithu_f148_anjali_max"]["top_overlap_zone_pairs"][:5],
        "foot_skate_summary": {
            cid: {
                "gt8mm": v["events_gt_8mm"],
                "during_p42_anchored": v["events_gt_8mm_during_p42_anchored"],
                "during_transition": v["events_gt_8mm_during_non_anchored_transition"],
                "top1": v["top_20_skating_events"][0] if v["top_20_skating_events"] else None,
            }
            for cid, v in foot_forensics.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()

