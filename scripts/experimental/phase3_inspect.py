"""Phase 3 Preflight Inspection Script (Read-Only Audit of Phase 1, 2, 4.1, and 4.2 Assets).

Runs in Blender 5.3.0 headless Python against existing experimental `.blend` files
and JSON validation reports without modifying any existing file.

Produces:
  - `data/blender/experimental/phase3/phase3_preflight_report.json`

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3_inspect.py"
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

PROD_GLB = ROOT / "frontend" / "public" / "models" / "natya_dancer.glb"
PHASE1_APOSE = EXP_DIR / "phase1_dancer_apose.blend"
PHASE1_DEFORM = EXP_DIR / "phase1_deform_test.blend"
PHASE1_METRICS = EXP_DIR / "phase1_audit_metrics.json"
PHASE1_LANDMARKS = EXP_DIR / "phase1_joint_landmarks.json"
PHASE2_RIGGED = EXP_DIR / "phase2_rigged_dancer.blend"
PHASE2_REPORT = EXP_DIR / "phase2_validation_report.json"
MANIFEST_PATH = EXP_DIR / "bone_mapping_manifest.json"
PHASE4_1_REPORT = EXP_DIR / "phase4_1_validation_report.json"
PHASE4_2_REPORT = EXP_DIR / "phase4_2_validation_report.json"
PHASE4_2_ABLATION = EXP_DIR / "phase4_2_ablation.json"

OUT_JSON = PHASE3_DIR / "phase3_preflight_report.json"

PHASE4_2_CLIPS = (
    "01_nattadavu_araimandi",
    "02_kudithu_mettu",
    "03_thaiyathaihi_combined",
    "04_srija_jathi_sequence",
)


def _ensure_d_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _run_git_probe() -> dict[str, Any]:
    """Capture non-destructive Git status and diff stats."""
    st = subprocess.run(
        ["git", "status", "--short"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    df = subprocess.run(
        ["git", "diff", "--stat"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [ln for ln in st.stdout.splitlines() if ln.strip()]
    tracked_modified = [ln for ln in lines if not ln.startswith("??")]
    untracked = [ln for ln in lines if ln.startswith("??")]
    return {
        "git_status_exit_code": st.returncode,
        "tracked_modified": tracked_modified,
        "untracked_entries": untracked,
        "git_diff_stat": df.stdout.strip(),
    }


def _disk_stats() -> dict[str, Any]:
    d_usage = shutil.disk_usage("D:\\")
    c_usage = shutil.disk_usage("C:\\")
    return {
        "D_free_gb": round(d_usage.free / (1024.0 ** 3), 2),
        "D_total_gb": round(d_usage.total / (1024.0 ** 3), 2),
        "C_free_gb": round(c_usage.free / (1024.0 ** 3), 2),
    }


def _classify_bvh_region(pt: Vector) -> str:
    if pt.z >= 1.40:
        return "head_face"
    if pt.z <= 0.12:
        return "foot_ankle_toes"
    if abs(pt.x) >= 0.42:
        return "hand_fingers"
    if 0.36 <= pt.z <= 0.56:
        return "knee_popliteal"
    if 1.12 <= pt.z <= 1.35 and abs(pt.x) >= 0.08:
        return "shoulder_axilla"
    return "torso_groin_other"


def _analyze_mesh_topology(obj: bpy.types.Object) -> dict[str, Any]:
    """Deep topology, manifold, UV, symmetry, edge length, and rest self-intersection audit."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    tris = sum(1 for f in bm.faces if len(f.verts) == 3)
    ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    boundary = sum(1 for e in bm.edges if e.is_boundary)
    loose_verts = sum(1 for v in bm.verts if not v.link_edges)

    coords = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)
    edge_lens = np.array([e.calc_length() for e in bm.edges], dtype=np.float64) if bm.edges else np.zeros(1)

    # Full-mesh X symmetry error (sampled in fast vectorized batches or exact KDTree via mathutils)
    from mathutils.kdtree import KDTree

    kd = KDTree(len(coords))
    for i, c in enumerate(coords):
        kd.insert(Vector((float(c[0]), float(c[1]), float(c[2]))), i)
    kd.balance()
    sym_errs = []
    for c in coords:
        _, _, dist = kd.find(Vector((-float(c[0]), float(c[1]), float(c[2]))))
        sym_errs.append(float(dist) * 1000.0)
    sym_arr = np.asarray(sym_errs, dtype=np.float64)

    # Non-adjacent rest-pose self-intersections
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    bvh = BVHTree.FromBMesh(bm)
    overlaps = bvh.overlap(bvh)
    poly_verts = [set(v.index for v in f.verts) for f in bm.faces]
    poly_centers = [f.calc_center_median() for f in bm.faces]
    non_adj_by_region: dict[str, int] = {}
    sample_locations: list[dict[str, Any]] = []
    for f1, f2 in overlaps:
        if f1 >= f2:
            continue
        if poly_verts[f1] & poly_verts[f2]:
            continue
        cen = 0.5 * (poly_centers[f1] + poly_centers[f2])
        reg = _classify_bvh_region(cen)
        non_adj_by_region[reg] = non_adj_by_region.get(reg, 0) + 1
        if len(sample_locations) < 12:
            sample_locations.append(
                {
                    "region": reg,
                    "center_m": [round(float(cen.x), 4), round(float(cen.y), 4), round(float(cen.z), 4)],
                }
            )

    uv_info: dict[str, Any] = {"layers": [u.name for u in obj.data.uv_layers]}
    if obj.data.uv_layers:
        uv_layer = obj.data.uv_layers.active.data
        uvs = np.array([[d.uv[0], d.uv[1]] for d in uv_layer], dtype=np.float64)
        uv_info["u_range"] = [round(float(uvs[:, 0].min()), 4), round(float(uvs[:, 0].max()), 4)]
        uv_info["v_range"] = [round(float(uvs[:, 1].min()), 4), round(float(uvs[:, 1].max()), 4)]

    bm.free()
    n_faces = max(len(obj.data.polygons), 1)
    return {
        "name": obj.name,
        "vertices": len(obj.data.vertices),
        "edges": len(obj.data.edges),
        "faces": len(obj.data.polygons),
        "quads": quads,
        "tris": tris,
        "ngons": ngons,
        "quad_pct": round(100.0 * quads / n_faces, 2),
        "non_manifold_edges": non_manifold,
        "boundary_edges": boundary,
        "loose_verts": loose_verts,
        "symmetry_max_err_mm": round(float(sym_arr.max()), 4) if len(sym_arr) else 0.0,
        "symmetry_p99_err_mm": round(float(np.percentile(sym_arr, 99)), 4) if len(sym_arr) else 0.0,
        "edge_len_mm": {
            "min": round(float(edge_lens.min()) * 1000.0, 3),
            "p05": round(float(np.percentile(edge_lens, 5)) * 1000.0, 3),
            "median": round(float(np.median(edge_lens)) * 1000.0, 3),
            "p95": round(float(np.percentile(edge_lens, 95)) * 1000.0, 3),
            "max": round(float(edge_lens.max()) * 1000.0, 3),
        },
        "rest_non_adjacent_self_intersections_total": sum(non_adj_by_region.values()),
        "rest_self_intersections_by_region": non_adj_by_region,
        "rest_overlap_samples": sample_locations,
        "bbox_min_m": [round(float(x), 4) for x in coords.min(axis=0)],
        "bbox_max_m": [round(float(x), 4) for x in coords.max(axis=0)],
        "height_m": round(float(coords[:, 2].max() - coords[:, 2].min()), 4),
        "uv": uv_info,
        "materials": [m.name if m else None for m in obj.data.materials],
        "modifiers": [{"name": m.name, "type": m.type} for m in obj.modifiers],
    }


def _analyze_joint_zone_density(body_obj: bpy.types.Object, landmarks: dict[str, list[float]]) -> dict[str, Any]:
    """Measure edge density, vertex counts, and toe/finger separation in critical articulation zones."""
    mesh = body_obj.data
    coords = np.array([[v.co.x, v.co.y, v.co.z] for v in mesh.vertices], dtype=np.float64)
    edges = np.array([[int(e.vertices[0]), int(e.vertices[1])] for e in mesh.edges], dtype=np.int64)
    edge_mids = 0.5 * (coords[edges[:, 0]] + coords[edges[:, 1]])
    edge_lens_mm = np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1) * 1000.0

    def pt(k: str) -> np.ndarray:
        return np.asarray(landmarks[k], dtype=np.float64)

    zones_spec = {
        "shoulder_axilla_L": (pt("joint-l-shoulder"), 0.085),
        "elbow_L": (pt("joint-l-elbow"), 0.065),
        "wrist_L": (pt("joint-l-hand"), 0.045),
        "hand_fingers_L": (pt("joint-l-hand-3"), 0.095),
        "hip_groin_L": (pt("joint-l-upper-leg"), 0.115),
        "knee_popliteal_L": (pt("joint-l-knee"), 0.080),
        "ankle_heel_L": (pt("joint-l-ankle"), 0.075),
        "head_face": (np.array([0.0, -0.08, 1.515]), 0.115),
    }

    zone_stats: dict[str, Any] = {}
    for zname, (center, rad) in zones_spec.items():
        v_mask = np.linalg.norm(coords - center, axis=1) <= rad
        e_mask = np.linalg.norm(edge_mids - center, axis=1) <= rad
        z_lens = edge_lens_mm[e_mask]
        zone_stats[zname] = {
            "vertex_count": int(np.sum(v_mask)),
            "edge_count": int(np.sum(e_mask)),
            "edge_len_mm_min": round(float(z_lens.min()), 2) if len(z_lens) else 0.0,
            "edge_len_mm_median": round(float(np.median(z_lens)), 2) if len(z_lens) else 0.0,
            "edge_len_mm_max": round(float(z_lens.max()), 2) if len(z_lens) else 0.0,
        }

    # Check actual head height (crown to chin vertices around midline front)
    chin_pts = coords[(coords[:, 2] >= 1.38) & (coords[:, 2] <= 1.46) & (coords[:, 1] < -0.05) & (np.abs(coords[:, 0]) < 0.03)]
    chin_z = float(chin_pts[:, 2].min()) if len(chin_pts) else 1.41
    crown_z = float(coords[:, 2].max())
    actual_head_h = crown_z - chin_z

    # Count distinct loops around left knee & left elbow along limb axis for crease resolution check
    th_dir = pt("joint-l-knee") - pt("joint-l-upper-leg")
    th_u = th_dir / max(np.linalg.norm(th_dir), 1e-6)
    sh_dir = pt("joint-l-ankle") - pt("joint-l-knee")
    sh_u = sh_dir / max(np.linalg.norm(sh_dir), 1e-6)
    knee_axis = 0.5 * (th_u + sh_u)
    knee_axis /= max(np.linalg.norm(knee_axis), 1e-6)
    kn_d = coords - pt("joint-l-knee")
    kn_local_band = np.linalg.norm(kn_d, axis=1) < 0.07
    kn_z_vals = np.round((kn_d[kn_local_band] @ knee_axis) * 100.0, 1)

    return {
        "zones": zone_stats,
        "crown_to_chin_head_height_m": round(actual_head_h, 4),
        "head_to_body_ratio": round(float(coords[:, 2].max()) / max(actual_head_h, 1e-4), 2),
        "knee_band_unique_1cm_rings_approx": int(len(np.unique(np.round(kn_z_vals * 0.5, 0)))),
    }


def _audit_skinning_weights(obj: bpy.types.Object, deform_bone_names: set[str]) -> dict[str, Any]:
    """Audit LBS runtime safety: zero-weight verts, sum drift, >4 influences per vert, unused groups."""
    mesh = obj.data
    n_verts = len(mesh.vertices)
    vg_names = {vg.index: vg.name for vg in obj.vertex_groups}

    sums: list[float] = []
    inf_counts: list[int] = []
    zero_verts = 0
    invalid_weights = 0
    non_deform_group_verts = 0
    per_bone_verts: dict[str, int] = {b: 0 for b in sorted(deform_bone_names)}

    for v in mesh.vertices:
        w_sum = 0.0
        n_nz = 0
        has_non_def = False
        for g in v.groups:
            w = float(g.weight)
            if math.isnan(w) or math.isinf(w) or w < 0.0 or w > 1.0001:
                invalid_weights += 1
            if w > 1e-4:
                n_nz += 1
                w_sum += w
                gname = vg_names.get(g.group, "")
                if gname in per_bone_verts:
                    per_bone_verts[gname] += 1
                else:
                    has_non_def = True
        if has_non_def:
            non_deform_group_verts += 1
        if w_sum <= 1e-5:
            zero_verts += 1
        sums.append(w_sum)
        inf_counts.append(n_nz)

    sums_arr = np.asarray(sums, dtype=np.float64)
    inf_arr = np.asarray(inf_counts, dtype=np.int64)
    gt4 = int(np.sum(inf_arr > 4))
    sum_bad = int(np.sum(np.abs(sums_arr - 1.0) > 1e-3))

    unused_deform_bones = sorted(b for b, cnt in per_bone_verts.items() if cnt == 0)

    return {
        "object": obj.name,
        "vertices": n_verts,
        "vertex_groups_count": len(obj.vertex_groups),
        "zero_weight_verts": zero_verts,
        "invalid_weight_entries": invalid_weights,
        "weight_sum_min": round(float(sums_arr.min()), 5) if n_verts else 0.0,
        "weight_sum_max": round(float(sums_arr.max()), 5) if n_verts else 0.0,
        "verts_sum_not_1_gt_1e3": sum_bad,
        "max_influences_per_vertex": int(inf_arr.max()) if n_verts else 0,
        "verts_gt_4_influences": gt4,
        "pct_verts_gt_4_influences": round(100.0 * gt4 / max(n_verts, 1), 2),
        "verts_with_non_deform_groups": non_deform_group_verts,
        "unused_deform_bones_on_mesh": unused_deform_bones,
    }


def _audit_armature_and_manifest(rig_obj: bpy.types.Object, manifest: dict[str, Any]) -> dict[str, Any]:
    bones = rig_obj.data.bones
    def_bones = [b for b in bones if b.use_deform]
    expected = {e["blender_deform_bone"] for e in manifest["bones"]}
    actual = {b.name for b in def_bones}

    bbone_gt1 = {b.name: int(b.bbone_segments) for b in def_bones if b.bbone_segments > 1}
    non_def_parents = {
        b.name: b.parent.name
        for b in def_bones
        if b.parent is not None and not b.parent.use_deform
    }
    deform_roots = [b.name for b in def_bones if b.parent is None]

    # Measure rest roll angle offset between distal forearm twist and hand
    forearm_hand_roll_offset: dict[str, float] = {}
    for s in ("L", "R"):
        fa = rig_obj.data.bones.get(f"DEF-forearm.{s}.001")
        ha = rig_obj.data.bones.get(f"DEF-hand.{s}")
        if fa and ha:
            rel = fa.matrix_local.to_3x3().inverted() @ ha.matrix_local.to_3x3()
            e_yxz = rel.to_euler("YXZ")
            forearm_hand_roll_offset[s] = round(float(math.degrees(e_yxz.y)), 2)

    # Measure twist chain segment counts
    two_seg_limbs = [
        b.name
        for b in def_bones
        if b.name.endswith(".001") and any(k in b.name for k in ("upper_arm", "forearm", "thigh", "shin"))
    ]

    return {
        "rig_name": rig_obj.name,
        "total_bones": len(bones),
        "deform_bones_count": len(def_bones),
        "expected_manifest_bones_count": len(expected),
        "missing_manifest_bones": sorted(expected - actual),
        "extra_deform_bones": sorted(actual - expected),
        "manifest_exact_parity": expected == actual,
        "def_bones_with_bbone_segments_gt_1": bbone_gt1,
        "def_bones_parented_to_non_deform_org_mch_count": len(non_def_parents),
        "def_bones_with_non_deform_parent_sample": dict(list(non_def_parents.items())[:12]),
        "deform_bones_with_no_parent": deform_roots,
        "forearm_to_hand_rest_roll_offset_deg": forearm_hand_roll_offset,
        "twist_distal_segments": sorted(two_seg_limbs),
    }


def _check_phase4_2_scene(clip_id: str, manifest: dict[str, Any]) -> dict[str, Any]:
    bpath = EXP_DIR / f"phase4_2_retarget_{clip_id}.blend"
    bpy.ops.wm.open_mainfile(filepath=str(bpath))
    rig = bpy.data.objects["Experimental_Dancer_Rig"]
    body = bpy.data.objects["HumanBody_Base"]
    leo = bpy.data.objects["Practice_Leotard"]
    scene = bpy.context.scene

    lbs_ok = all(
        not m.use_deform_preserve_volume
        for o in bpy.data.objects
        for m in o.modifiers
        if m.type == "ARMATURE"
    )
    sk_names = [k.name for k in body.data.shape_keys.key_blocks] if body.data.shape_keys else []
    def_names = {b.name for b in rig.data.bones if b.use_deform}
    skin_body = _audit_skinning_weights(body, def_names)
    return {
        "blend_file": str(bpath.relative_to(ROOT)),
        "size_bytes": bpath.stat().st_size,
        "frame_range": [scene.frame_start, scene.frame_end],
        "fps": round(scene.render.fps / scene.render.fps_base, 3),
        "deform_bones_count": len(def_names),
        "manifest_parity": len(def_names) == manifest["deform_bone_count"],
        "use_deform_preserve_volume_false_everywhere": lbs_ok,
        "body_shape_keys": sk_names,
        "body_verts_gt_4_influences": skin_body["verts_gt_4_influences"],
        "leotard_modifiers": [{"name": m.name, "type": m.type} for m in leo.modifiers],
    }


def main() -> None:
    _ensure_d_temp()

    git_info = _run_git_probe()
    disk = _disk_stats()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    landmarks = json.loads(PHASE1_LANDMARKS.read_text(encoding="utf-8"))
    p1_metrics = json.loads(PHASE1_METRICS.read_text(encoding="utf-8"))
    p2_report = json.loads(PHASE2_REPORT.read_text(encoding="utf-8"))
    p41_report = json.loads(PHASE4_1_REPORT.read_text(encoding="utf-8"))
    p42_report = json.loads(PHASE4_2_REPORT.read_text(encoding="utf-8"))
    p42_ablation = json.loads(PHASE4_2_ABLATION.read_text(encoding="utf-8"))

    # --- Inspect Phase 1 neutral A-pose blend ---
    bpy.ops.wm.open_mainfile(filepath=str(PHASE1_APOSE))
    p1_objects = {o.name: o.type for o in bpy.data.objects}
    p1_body_audit = _analyze_mesh_topology(bpy.data.objects["HumanBody_Base"])
    p1_zone_density = _analyze_joint_zone_density(bpy.data.objects["HumanBody_Base"], landmarks)
    p1_leo_audit = _analyze_mesh_topology(bpy.data.objects["Practice_Leotard"])
    p1_accessories = [
        _analyze_mesh_topology(bpy.data.objects[n])
        for n in ("Eye_L", "Eye_R", "UpperTeeth", "LowerTeeth", "Tongue")
        if n in bpy.data.objects
    ]

    # --- Inspect Phase 2 rigged dancer blend ---
    bpy.ops.wm.open_mainfile(filepath=str(PHASE2_RIGGED))
    rig = bpy.data.objects["Experimental_Dancer_Rig"]
    body = bpy.data.objects["HumanBody_Base"]
    leo = bpy.data.objects["Practice_Leotard"]
    arm_check = _audit_armature_and_manifest(rig, manifest)
    def_names = {b.name for b in rig.data.bones if b.use_deform}
    p2_lbs_all_false = all(
        not m.use_deform_preserve_volume
        for o in bpy.data.objects
        for m in o.modifiers
        if m.type == "ARMATURE"
    )
    skin_audits = {
        "HumanBody_Base": _audit_skinning_weights(body, def_names),
        "Practice_Leotard": _audit_skinning_weights(leo, def_names),
    }
    for aname in ("Eye_L", "Eye_R", "UpperTeeth", "LowerTeeth", "Tongue"):
        if aname in bpy.data.objects:
            skin_audits[aname] = _audit_skinning_weights(bpy.data.objects[aname], def_names)
    p2_leo_audit = _analyze_mesh_topology(leo)

    # Check if Phase 2 deform scene also conforms strictly on shape keys / extra groups
    p42_scenes = {cid: _check_phase4_2_scene(cid, manifest) for cid in PHASE4_2_CLIPS}

    # Summarize Phase 4.2 metrics as quantitative baseline for Phase 3 acceptance criteria
    p42_baseline_summary: dict[str, Any] = {}
    for cid in PHASE4_2_CLIPS:
        c = p42_report["clips"][cid]
        d = c["deformation_metrics"]
        p42_baseline_summary[cid] = {
            "grounded_min_mesh_z_mean_mm": c["root_grounding_and_aerial"]["grounded_min_mesh_z_mean_mm"],
            "grounded_min_mesh_z_max_mm": c["root_grounding_and_aerial"]["grounded_min_mesh_z_max_mm"],
            "aerial_min_mesh_z_max_mm": c["root_grounding_and_aerial"]["aerial_min_mesh_z_max_mm"],
            "worst_penetration_mm": c["foot_floor_penetration"]["worst_penetration_mm"],
            "contact_skate_mean_mm_f_L_R": [
                c["foot_contact_semantics"]["L"]["true_contact_point_skate_mean_mm_f"],
                c["foot_contact_semantics"]["R"]["true_contact_point_skate_mean_mm_f"],
            ],
            "heel_raise_max_deg_L_R": [
                c["foot_and_toe_articulation"]["heel_raise_L_max_deg"],
                c["foot_and_toe_articulation"]["heel_raise_R_max_deg"],
            ],
            "wrist_flex_max_deg_L_R": [
                c["hand_and_wrist_articulation"]["wrist_flex_L_max_deg"],
                c["hand_and_wrist_articulation"]["wrist_flex_R_max_deg"],
            ],
            "max_edge_stretch_ratio": d["max_edge_stretch_ratio"],
            "min_edge_compression_ratio": d["min_edge_compression_ratio"],
            "edges_gt_1_8x": d["max_edges_gt_1_8x"],
            "edges_lt_0_4x": d["max_edges_lt_0_4x"],
            "worst_knee_popliteal_overlaps": d["worst_knee_popliteal_overlaps"],
            "worst_bvh_total_overlaps": d["worst_bvh_total_overlaps"],
            "worst_bvh_zones": d["worst_bvh_zones"],
            "knee_flex_corr_L_R": [
                c["source_vs_retargeted_fidelity"]["knee_flex_L_pearson_r"],
                c["source_vs_retargeted_fidelity"]["knee_flex_R_pearson_r"],
            ],
        }

    report = {
        "schema_version": "1.0",
        "phase": "Phase 3 Preflight Inspection",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "blender_version": bpy.app.version_string,
        "environment": {
            "disk": disk,
            "git": git_info,
            "production_glb": {
                "path": str(PROD_GLB.relative_to(ROOT)),
                "exists": PROD_GLB.is_file(),
                "size_bytes": PROD_GLB.stat().st_size if PROD_GLB.is_file() else 0,
            },
        },
        "existing_experimental_assets_verified": {
            "phase1_apose_objects": p1_objects,
            "phase1_metrics_json_height_m": p1_metrics["anthropometry"]["standing_height_m"],
            "phase1_landmarks_count": len(landmarks),
            "phase2_validation_tests": list(p2_report["tests"].keys()),
            "phase4_1_clips_validated": list(p41_report["clips"].keys()),
            "phase4_2_clips_validated": list(p42_report["clips"].keys()),
            "phase4_2_ablation": p42_ablation,
        },
        "phase1_body_inspection": {
            "body_mesh": p1_body_audit,
            "joint_zone_density": p1_zone_density,
            "leotard_mesh": p1_leo_audit,
            "accessories": p1_accessories,
        },
        "phase2_rig_and_skinning_inspection": {
            "lbs_use_deform_preserve_volume_false_everywhere": p2_lbs_all_false,
            "armature_and_manifest": arm_check,
            "leotard_rebuilt_topology": p2_leo_audit,
            "skinning_audits": skin_audits,
            "phase2_stress_test_summary": p2_report["tests"],
        },
        "phase4_2_scenes_and_baseline": {
            "scenes": p42_scenes,
            "metrics_baseline": p42_baseline_summary,
        },
    }

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"PHASE3_PREFLIGHT_OK -> {OUT_JSON}")


if __name__ == "__main__":
    main()

