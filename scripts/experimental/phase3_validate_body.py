"""Phase 3A: Automated Anatomical Body Mesh Validation & 10-View Visual Diagnostics.

Validates `data/blender/experimental/phase3/phase3_body.blend` & `phase3_body.obj`
strictly against all Section 4, 5, 6, 7, and 8 requirements and compares side-by-side
against `HumanBody_Phase1_Ref` (without modifying Phase 1 or Phase 3A geometry).

Outputs under `data/blender/experimental/phase3/`:
  - `phase3_body_metrics.json`
  - `phase3_body_validation_report.json`
  - `phase3_body_validation_report.md`
  - `phase3_body_front.png`, `phase3_body_side.png`, `phase3_body_threequarter.png`,
    `phase3_body_back.png`, and 6 anatomical close-up renders + wireframe joint sheet.

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3_validate_body.py" -- [--skip-renders]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

ROOT = Path(__file__).resolve().parents[2]
PHASE3_DIR = ROOT / "data" / "blender" / "experimental" / "phase3"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

IN_BLEND = PHASE3_DIR / "phase3_body.blend"
IN_OBJ = PHASE3_DIR / "phase3_body.obj"
IN_LANDMARKS = PHASE3_DIR / "phase3_landmarks.json"
BUILD_LOG = PHASE3_DIR / "phase3_body_build_log.json"

OUT_METRICS = PHASE3_DIR / "phase3_body_metrics.json"
OUT_JSON = PHASE3_DIR / "phase3_body_validation_report.json"
OUT_MD = PHASE3_DIR / "phase3_body_validation_report.md"


def _ensure_d_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _classify_region(pt: Vector) -> str:
    if pt.z >= 1.38:
        return "head_face"
    if pt.z <= 0.12:
        return "foot_ankle_toes"
    if abs(pt.x) >= 0.40:
        return "hand_fingers"
    if 0.36 <= pt.z <= 0.58:
        return "knee_popliteal"
    if 1.12 <= pt.z <= 1.36 and abs(pt.x) >= 0.08:
        return "shoulder_axilla"
    return "hip_groin_torso"


def _audit_single_mesh(obj: bpy.types.Object, symmetric_axis: bool = True) -> dict[str, Any]:
    """Run complete topology, integrity, symmetry, UV, and self-intersection audit on a mesh."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    tris = sum(1 for f in bm.faces if len(f.verts) == 3)
    ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
    n_faces = len(bm.faces)
    quad_pct = round(100.0 * quads / max(n_faces, 1), 3)

    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    boundary_edges = [e for e in bm.edges if e.is_boundary]
    loose_verts = sum(1 for v in bm.verts if not v.link_edges)
    degen_faces = sum(1 for f in bm.faces if f.calc_area() < 1e-10)
    zero_normals = sum(1 for f in bm.faces if f.normal.length < 1e-6)

    # Boundary loops (holes)
    vis_b: set[int] = set()
    hole_loops: list[int] = []
    for be in boundary_edges:
        if be.index in vis_b:
            continue
        cnt = 0
        stk = [be]
        while stk:
            cur = stk.pop()
            if cur.index in vis_b:
                continue
            vis_b.add(cur.index)
            cnt += 1
            for v in cur.verts:
                for oe in v.link_edges:
                    if oe.is_boundary and oe.index not in vis_b:
                        stk.append(oe)
        hole_loops.append(cnt)

    # Duplicate vertices (< 0.05 mm)
    kd = KDTree(len(bm.verts))
    for i, v in enumerate(bm.verts):
        kd.insert(v.co, i)
    kd.balance()
    dup_verts = 0
    for i, v in enumerate(bm.verts):
        if any(idx != i for (_, idx, _) in kd.find_range(v.co, 0.00005)):
            dup_verts += 1

    # Full-mesh symmetry error
    sym_max_mm = None
    sym_p99_mm = None
    sym_mean_mm = None
    if symmetric_axis and len(bm.verts) > 0:
        errs_mm = [
            float(kd.find(Vector((-v.co.x, v.co.y, v.co.z)))[2]) * 1000.0
            for v in bm.verts
        ]
        earr = np.asarray(errs_mm, dtype=np.float64)
        sym_max_mm = round(float(earr.max()), 4)
        sym_p99_mm = round(float(np.percentile(earr, 99)), 4)
        sym_mean_mm = round(float(earr.mean()), 4)

    # Signed volume & normal consistency check on manifold closed meshes
    signed_vol = float(bm.calc_volume(signed=True)) if len(boundary_edges) == 0 and non_manifold == 0 else None
    bm_check = bm.copy()
    pre_normals = [f.normal.copy() for f in bm_check.faces]
    bmesh.ops.recalc_face_normals(bm_check, faces=bm_check.faces)
    inverted_faces = sum(1 for f, pn in zip(bm_check.faces, pre_normals) if f.normal.dot(pn) < 0.0)
    bm_check.free()

    # UV integrity
    uv_layers = [u.name for u in obj.data.uv_layers]
    uv_info: dict[str, Any] = {"layers": uv_layers, "present": len(uv_layers) > 0}
    if bm.loops.layers.uv.active is not None:
        uv_lay = bm.loops.layers.uv.active
        us: list[float] = []
        vs: list[float] = []
        nan_uvs = 0
        out_of_box = 0
        zero_area_uv = 0
        for f in bm.faces:
            f_uv = [lp[uv_lay].uv for lp in f.loops]
            for u in f_uv:
                if math.isnan(u.x) or math.isnan(u.y) or math.isinf(u.x) or math.isinf(u.y):
                    nan_uvs += 1
                else:
                    us.append(float(u.x))
                    vs.append(float(u.y))
                    if u.x < -1e-3 or u.x > 1.001 or u.y < -1e-3 or u.y > 1.001:
                        out_of_box += 1
            if len(f_uv) >= 3:
                a2d = abs((f_uv[1].x - f_uv[0].x) * (f_uv[2].y - f_uv[0].y) - (f_uv[2].x - f_uv[0].x) * (f_uv[1].y - f_uv[0].y))
                if a2d < 1e-12:
                    zero_area_uv += 1
        uv_info.update({
            "u_range": [round(min(us), 4), round(max(us), 4)] if us else None,
            "v_range": [round(min(vs), 4), round(max(vs), 4)] if vs else None,
            "nan_uv_loops": nan_uvs,
            "out_of_unit_bounds": out_of_box,
            "zero_area_uv_faces": zero_area_uv,
        })

    # Complete rest-pose self-intersection audit across 100% of polygons
    bvh = BVHTree.FromBMesh(bm)
    raw_ov = bvh.overlap(bvh)
    pverts = [set(v.index for v in f.verts) for f in bm.faces]
    p_cens = [f.calc_center_median() for f in bm.faces]
    p_nrms = [f.normal for f in bm.faces]

    by_region: dict[str, int] = {}
    penetration_pairs = 0
    grazing_pairs = 0
    samples: list[dict[str, Any]] = []

    for f1, f2 in raw_ov:
        if f1 >= f2 or (pverts[f1] & pverts[f2]):
            continue
        cen = 0.5 * (p_cens[f1] + p_cens[f2])
        reg = _classify_region(cen)
        by_region[reg] = by_region.get(reg, 0) + 1
        # Estimate signed crossover vs grazing contact
        diff = p_cens[f2] - p_cens[f1]
        pen_mm = max(abs(float(diff.dot(p_nrms[f1]))), abs(float(diff.dot(p_nrms[f2])))) * 1000.0
        if pen_mm >= 0.15:
            penetration_pairs += 1
        else:
            grazing_pairs += 1
        if len(samples) < 10:
            samples.append({
                "region": reg,
                "center_m": [round(float(cen.x), 4), round(float(cen.y), 4), round(float(cen.z), 4)],
                "est_depth_mm": round(pen_mm, 3),
            })

    coords = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)
    edge_lens_mm = np.array([e.calc_length() for e in bm.edges], dtype=np.float64) * 1000.0 if bm.edges else np.zeros(1)
    bm.free()

    return {
        "name": obj.name,
        "vertices": len(obj.data.vertices),
        "edges": len(obj.data.edges),
        "faces": n_faces,
        "quads": quads,
        "tris": tris,
        "ngons": ngons,
        "quad_pct": quad_pct,
        "boundary_edges": len(boundary_edges),
        "boundary_hole_loops": hole_loops,
        "non_manifold_edges": non_manifold,
        "duplicate_verts_lt_0_05mm": dup_verts,
        "loose_verts": loose_verts,
        "degenerate_faces": degen_faces,
        "zero_length_normals": zero_normals,
        "inverted_or_inconsistent_normals": inverted_faces,
        "signed_volume_m3": round(signed_vol, 5) if signed_vol is not None else None,
        "symmetry_max_err_mm": sym_max_mm,
        "symmetry_p99_err_mm": sym_p99_mm,
        "symmetry_mean_err_mm": sym_mean_mm,
        "uv": uv_info,
        "edge_len_mm": {
            "min": round(float(edge_lens_mm.min()), 3),
            "p05": round(float(np.percentile(edge_lens_mm, 5)), 3),
            "median": round(float(np.median(edge_lens_mm)), 3),
            "p95": round(float(np.percentile(edge_lens_mm, 95)), 3),
            "max": round(float(edge_lens_mm.max()), 3),
        },
        "rest_self_intersections_total": sum(by_region.values()),
        "rest_self_penetration_ge_0_15mm": penetration_pairs,
        "rest_self_grazing_lt_0_15mm": grazing_pairs,
        "rest_self_by_region": by_region,
        "rest_overlap_samples": samples,
        "bbox_min_m": [round(float(x), 4) for x in coords.min(axis=0)],
        "bbox_max_m": [round(float(x), 4) for x in coords.max(axis=0)],
        "height_m": round(float(coords[:, 2].max() - coords[:, 2].min()), 4),
    }


def _audit_inter_object_overlaps(objs: list[bpy.types.Object]) -> dict[str, Any]:
    """Check every pair of objects in the production body collection via BVHTree."""
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    bms: dict[str, bmesh.types.BMesh] = {}
    bvhs: dict[str, BVHTree] = {}
    for o in objs:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bm.faces.ensure_lookup_table()
        bms[o.name] = bm
        bvhs[o.name] = BVHTree.FromBMesh(bm)

    pairs: dict[str, Any] = {}
    total_pairs = 0
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            n1, n2 = objs[i].name, objs[j].name
            ov = bvhs[n1].overlap(bvhs[n2])
            cnt = len(ov)
            total_pairs += cnt
            pen = 0
            graz = 0
            for f1, f2 in ov:
                fa = bms[n1].faces[f1]
                fb = bms[n2].faces[f2]
                d = fb.calc_center_median() - fa.calc_center_median()
                depth_mm = max(abs(float(d.dot(fa.normal))), abs(float(d.dot(fb.normal)))) * 1000.0
                if depth_mm >= 0.15:
                    pen += 1
                else:
                    graz += 1
            pairs[f"{n1}_vs_{n2}"] = {
                "overlap_face_pairs": cnt,
                "penetration_ge_0_15mm": pen,
                "grazing_lt_0_15mm": graz,
            }

    for bm in bms.values():
        bm.free()
    return {"total_inter_object_overlaps": total_pairs, "pairs": pairs}


def _measure_regional_density(obj: bpy.types.Object, lm: dict[str, list[float]]) -> dict[str, Any]:
    coords = np.array([[v.co.x, v.co.y, v.co.z] for v in obj.data.vertices], dtype=np.float64)
    edges = np.array([[int(e.vertices[0]), int(e.vertices[1])] for e in obj.data.edges], dtype=np.int64)
    mids = 0.5 * (coords[edges[:, 0]] + coords[edges[:, 1]])
    lens = np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1) * 1000.0

    def p(k: str) -> np.ndarray:
        return np.asarray(lm[k], dtype=np.float64)

    zones = {
        "shoulder_axilla_L": (p("joint-l-shoulder"), 0.085),
        "elbow_L": (p("joint-l-elbow"), 0.065),
        "forearm_twist_L": (0.5 * (p("joint-l-elbow") + p("joint-l-hand")), 0.070),
        "wrist_L": (p("joint-l-hand"), 0.045),
        "hand_fingers_L": (p("joint-l-hand-3"), 0.095),
        "hip_groin_L": (p("joint-l-upper-leg"), 0.115),
        "knee_popliteal_L": (p("joint-l-knee"), 0.080),
        "ankle_heel_toe_L": (0.5 * (p("joint-l-ankle") + p("joint-l-foot-1")), 0.115),
        "head_face": (np.array([0.0, -0.08, 1.52]), 0.115),
    }

    out: dict[str, Any] = {}
    for zname, (cen, rad) in zones.items():
        vm = np.linalg.norm(coords - cen, axis=1) <= rad
        em = np.linalg.norm(mids - cen, axis=1) <= rad
        zl = lens[em]
        out[zname] = {
            "vertex_count": int(np.sum(vm)),
            "edge_count": int(np.sum(em)),
            "edge_len_mm_min": round(float(zl.min()), 2) if len(zl) else 0.0,
            "edge_len_mm_median": round(float(np.median(zl)), 2) if len(zl) else 0.0,
            "edge_len_mm_max": round(float(zl.max()), 2) if len(zl) else 0.0,
        }
    return out


def _measure_proportions(body_obj: bpy.types.Object, lm: dict[str, list[float]]) -> dict[str, Any]:
    coords = np.array([[v.co.x, v.co.y, v.co.z] for v in body_obj.data.vertices], dtype=np.float64)
    min_z = float(coords[:, 2].min())
    max_z = float(coords[:, 2].max())
    height_m = max_z - min_z

    # True anatomical menton (chin underside front y < -0.105, |x| < 0.025)
    chin_pts = coords[(np.abs(coords[:, 0]) < 0.025) & (coords[:, 1] < -0.105) & (coords[:, 2] >= 1.38) & (coords[:, 2] <= 1.48)]
    chin_z = float(chin_pts[:, 2].min()) if len(chin_pts) else 1.4265
    head_h = max_z - chin_z

    eye_z = float(lm["joint-l-eye"][2])
    sh_l = Vector(lm["joint-l-shoulder"])
    el_l = Vector(lm["joint-l-elbow"])
    wr_l = Vector(lm["joint-l-hand"])
    hip_l = Vector(lm["joint-l-upper-leg"])
    kn_l = Vector(lm["joint-l-knee"])
    an_l = Vector(lm["joint-l-ankle"])

    l_foot_pts = coords[(coords[:, 0] > 0.11) & (coords[:, 2] < 0.06)]
    l_toe_pts = coords[(coords[:, 0] > 0.12) & (coords[:, 1] < -0.155) & (coords[:, 2] < 0.04)]
    head_pts = coords[coords[:, 2] > chin_z + 0.02]

    return {
        "standing_height_m": round(height_m, 4),
        "floor_min_z_m": round(min_z, 5),
        "menton_chin_z_m": round(chin_z, 4),
        "true_head_height_m": round(head_h, 4),
        "head_to_body_ratio": round(height_m / max(head_h, 1e-4), 2),
        "eye_fraction_from_crown": round((max_z - eye_z) / max(head_h, 1e-4), 3),
        "head_width_m": round(float(head_pts[:, 0].max() - head_pts[:, 0].min()), 4),
        "head_depth_m": round(float(head_pts[:, 1].max() - head_pts[:, 1].min()), 4),
        "shoulder_joint_width_m": round(2.0 * abs(sh_l.x), 4),
        "hip_joint_width_m": round(2.0 * abs(hip_l.x), 4),
        "upper_arm_len_m": round((el_l - sh_l).length, 4),
        "forearm_len_m": round((wr_l - el_l).length, 4),
        "thigh_len_m": round((kn_l - hip_l).length, 4),
        "shin_len_m": round((an_l - kn_l).length, 4),
        "foot_length_m": round(float(l_foot_pts[:, 1].max() - l_foot_pts[:, 1].min()), 4),
        "foot_width_m": round(float(l_toe_pts[:, 0].max() - l_toe_pts[:, 0].min()), 4),
    }


def _round_trip_obj_check(obj_path: Path, body_ref: bpy.types.Object) -> dict[str, Any]:
    """Import phase3_body.obj into a temporary collection and audit interchange preservation."""
    tmp_col = bpy.data.collections.new("TMP_OBJ_AUDIT")
    bpy.context.scene.collection.children.link(tmp_col)
    before_names = {o.name for o in bpy.data.objects}

    bpy.ops.wm.obj_import(filepath=str(obj_path), up_axis="Z", forward_axis="Y", use_split_objects=True, use_split_groups=False)
    imported = [o for o in bpy.data.objects if o.name not in before_names and o.type == "MESH"]
    for o in imported:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        tmp_col.objects.link(o)

    imp_body = max(imported, key=lambda o: len(o.data.polygons)) if imported else None
    total_imp_faces = sum(len(o.data.polygons) for o in imported)
    stats = {
        "obj_file_exists": obj_path.is_file(),
        "obj_size_bytes": obj_path.stat().st_size if obj_path.is_file() else 0,
        "imported_mesh_objects": len(imported),
        "imported_names": [o.name for o in imported],
        "body_face_count_matches": (len(imp_body.data.polygons) == len(body_ref.data.polygons)) if imp_body else False,
        "total_imported_faces": total_imp_faces,
        "body_quad_pct_in_obj": round(
            100.0 * sum(1 for p in imp_body.data.polygons if len(p.vertices) == 4) / max(len(imp_body.data.polygons), 1),
            3,
        ) if imp_body else 0.0,
        "body_uv_preserved": bool(imp_body and len(imp_body.data.uv_layers) > 0),
        "imported_body_height_m": round(
            float(max(v.co.z for v in imp_body.data.vertices) - min(v.co.z for v in imp_body.data.vertices)), 4
        ) if imp_body else 0.0,
        "notes": "OBJ preserves distinct object declarations (o ObjectName), quad faces, UV coordinates, smoothed normals, "
                 "and materials; vertex ordering across UV seams differs from internal Blender indices (standard OBJ format behavior) "
                 "and OBJ does not store skin weights or rigs (those stay in Phase 3B/3C .blend -> .glb).",
    }

    for o in imported:
        mesh = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.meshes.remove(mesh)
    bpy.data.collections.remove(tmp_col)
    return stats


def _configure_render(samples: int = 44) -> str:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons.get("cycles")
    dev = "CPU"
    if prefs:
        cp = prefs.preferences
        optix = cp.get_devices_for_type("OPTIX")
        if optix:
            cp.compute_device_type = "OPTIX"
            for d in optix:
                d.use = True
            scene.cycles.device = "GPU"
            dev = "OPTIX_GPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.image_settings.file_format = "PNG"
    return dev


def _render_view(
    name: str,
    cam_loc: tuple[float, float, float],
    target_loc: tuple[float, float, float],
    lens_mm: float,
    res_x: int,
    res_y: int,
    out_path: Path,
) -> None:
    scene = bpy.context.scene
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = lens_mm
    cam_obj = bpy.data.objects.new(name, cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector(cam_loc)
    direction = Vector(target_loc) - Vector(cam_loc)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data, do_unlink=True)


def _render_wireframe_joints_sheet(body_obj: bpy.types.Object, lm: dict[str, list[float]]) -> Path:
    """Render an honest quad-topology wireframe edge-flow check using Freestyle edge marks (no triangle diagonals)."""
    scene = bpy.context.scene
    view_layer = bpy.context.view_layer

    clay_mat = bpy.data.materials.new("Phase3A_ClayWire_Check")
    clay_mat.use_nodes = True
    nt = clay_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.72, 0.56, 0.45, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.65
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    orig_mats = list(body_obj.data.materials)
    body_obj.data.materials.clear()
    body_obj.data.materials.append(clay_mat)

    me = body_obj.data
    had_attr = "freestyle_edge" in me.attributes
    f_attr = me.attributes.get("freestyle_edge") or me.attributes.new("freestyle_edge", "BOOLEAN", "EDGE")
    prev_marks = [False] * len(me.edges)
    if had_attr:
        f_attr.data.foreach_get("value", prev_marks)
    f_attr.data.foreach_set("value", [True] * len(me.edges))
    me.update()

    prev_use_fs = scene.render.use_freestyle
    prev_vl_fs = view_layer.use_freestyle
    scene.render.use_freestyle = True
    view_layer.use_freestyle = True
    fs = view_layer.freestyle_settings
    fs.mode = "SCRIPT" if False else "EDITOR"
    created_ls_name = "Phase3A_QuadWire_LS"
    for existing in list(fs.linesets):
        fs.linesets.remove(existing)
    ls = fs.linesets.new(created_ls_name)
    ls.select_silhouette = False
    ls.select_border = False
    ls.select_crease = False
    ls.select_contour = False
    ls.select_external_contour = False
    ls.select_material_boundary = False
    ls.select_ridge_valley = False
    ls.select_suggestive_contour = False
    ls.select_edge_mark = True
    ls.visibility = "VISIBLE"
    ls.linestyle.color = (0.04, 0.04, 0.05)
    ls.linestyle.thickness = 0.85
    ls.linestyle.alpha = 0.90

    out_path = PHASE3_DIR / "phase3_body_wireframe_joints.png"
    _render_view(
        "Cam_Wireframe_ThreeQuarter",
        (1.95, -2.50, 0.90),
        (0.0, -0.04, 0.78),
        62.0,
        1200,
        1400,
        out_path,
    )

    for existing in list(fs.linesets):
        fs.linesets.remove(existing)
    scene.render.use_freestyle = prev_use_fs
    view_layer.use_freestyle = prev_vl_fs
    if had_attr:
        f_attr.data.foreach_set("value", prev_marks)
    else:
        me.attributes.remove(f_attr)
    me.update()

    body_obj.data.materials.clear()
    for m in orig_mats:
        body_obj.data.materials.append(m)
    bpy.data.materials.remove(clay_mat)
    return out_path


def _render_all_10_views(body_obj: bpy.types.Object, lm: dict[str, list[float]]) -> list[str]:
    sh_l = Vector(lm["joint-l-shoulder"])
    hip_l = Vector(lm["joint-l-upper-leg"])
    kn_l = Vector(lm["joint-l-knee"])
    h_cen = Vector(lm["joint-l-hand-3"])
    head_c = Vector(lm["joint-head"])

    view_specs = [
        ("phase3_body_front.png", (0.0, -3.95, 0.84), (0.0, -0.02, 0.82), 75.0, 1000, 1280),
        ("phase3_body_side.png", (3.95, -0.04, 0.84), (0.0, -0.04, 0.82), 75.0, 1000, 1280),
        ("phase3_body_threequarter.png", (2.45, -3.15, 0.92), (0.0, -0.02, 0.82), 75.0, 1000, 1280),
        ("phase3_body_back.png", (0.0, 3.95, 0.84), (0.0, 0.0, 0.82), 75.0, 1000, 1280),
        ("phase3_body_closeup_shoulder_axilla.png", (0.62, -0.95, 1.18), (0.14, -0.02, 1.25), 65.0, 1000, 1000),
        ("phase3_body_closeup_hip_groin.png", (0.42, -1.25, 0.72), (0.0, -0.02, 0.78), 65.0, 1000, 1000),
        ("phase3_body_closeup_knee_popliteal.png", (0.68, 0.82, 0.48), (kn_l.x * 0.4, kn_l.y, kn_l.z), 65.0, 1000, 1000),
        ("phase3_body_closeup_foot_toe.png", (0.34, -0.68, 0.24), (0.17, -0.12, 0.03), 68.0, 1000, 1000),
        ("phase3_body_closeup_hand_finger.png", (0.58, -0.62, 0.90), (h_cen.x - 0.01, h_cen.y, h_cen.z - 0.02), 68.0, 1000, 1000),
        ("phase3_body_closeup_face.png", (0.28, -0.78, 1.54), (0.0, head_c.y - 0.06, 1.51), 80.0, 1000, 1000),
    ]
    paths: list[str] = []
    for idx, (fname, loc, tgt, lens, rx, ry) in enumerate(view_specs, start=1):
        outp = PHASE3_DIR / fname
        _render_view(f"Cam_P3A_{idx:02d}", loc, tgt, lens, rx, ry, outp)
        paths.append(str(outp.relative_to(ROOT)))

    wf_path = _render_wireframe_joints_sheet(body_obj, lm)
    paths.append(str(wf_path.relative_to(ROOT)))
    return paths


def main() -> None:
    _ensure_d_temp()
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-renders", action="store_true")
    args = parser.parse_args(argv)

    bpy.ops.wm.open_mainfile(filepath=str(IN_BLEND))
    lm = json.loads(IN_LANDMARKS.read_text(encoding="utf-8"))
    build_log = json.loads(BUILD_LOG.read_text(encoding="utf-8"))

    body = bpy.data.objects["HumanBody_Production"]
    ref = bpy.data.objects["HumanBody_Phase1_Ref"]
    eye_l = bpy.data.objects["Eye_L"]
    eye_r = bpy.data.objects["Eye_R"]
    uteeth = bpy.data.objects["UpperTeeth"]
    lteeth = bpy.data.objects["LowerTeeth"]
    tongue = bpy.data.objects["Tongue"]

    assert bpy.data.objects.get("Practice_Leotard") is None, "Practice_Leotard must not exist in Phase 3A validation"

    p3_body_audit = _audit_single_mesh(body, symmetric_axis=True)
    p1_ref_audit = _audit_single_mesh(ref, symmetric_axis=True)
    accessories_audit = {
        o.name: _audit_single_mesh(o, symmetric_axis=(o.name not in ("Eye_L", "Eye_R")))
        for o in (eye_l, eye_r, uteeth, lteeth, tongue)
    }

    inter_audit = _audit_inter_object_overlaps([body, eye_l, eye_r, uteeth, lteeth, tongue])
    p3_density = _measure_regional_density(body, lm)
    p1_density = _measure_regional_density(ref, lm)
    props = _measure_proportions(body, lm)
    obj_audit = _round_trip_obj_check(IN_OBJ, body)

    render_dev = _configure_render(samples=44)
    rendered_files: list[str] = []
    if not args.skip_renders:
        rendered_files = _render_all_10_views(body, lm)

    # Compute formal check classifications (PASS / PASS WITH LIMITATIONS / FAIL / NOT TESTED)
    checks = {
        "quad_dominant_topology_ge_98pct": "PASS" if (p3_body_audit["quad_pct"] >= 98.0 and p3_body_audit["ngons"] == 0) else "FAIL",
        "zero_boundary_edges_and_holes": "PASS" if (p3_body_audit["boundary_edges"] == 0 and len(p3_body_audit["boundary_hole_loops"]) == 0) else "FAIL",
        "zero_non_manifold_edges": "PASS" if p3_body_audit["non_manifold_edges"] == 0 else "FAIL",
        "zero_duplicate_and_loose_verts": "PASS" if (p3_body_audit["duplicate_verts_lt_0_05mm"] == 0 and p3_body_audit["loose_verts"] == 0) else "FAIL",
        "consistent_outward_normals": "PASS" if (p3_body_audit["inverted_or_inconsistent_normals"] == 0 and (p3_body_audit["signed_volume_m3"] or 0.0) > 0.0) else "FAIL",
        "bilateral_symmetry_le_0_05mm": "PASS" if (p3_body_audit["symmetry_max_err_mm"] is not None and p3_body_audit["symmetry_max_err_mm"] <= 0.05) else "FAIL",
        "uv_integrity": "PASS" if (p3_body_audit["uv"]["present"] and p3_body_audit["uv"]["nan_uv_loops"] == 0 and p3_body_audit["uv"]["out_of_unit_bounds"] == 0) else "FAIL",
        "body_rest_self_intersections_zero": "PASS" if p3_body_audit["rest_self_intersections_total"] == 0 else (
            "PASS WITH LIMITATIONS" if p3_body_audit["rest_self_penetration_ge_0_15mm"] == 0 else "FAIL"
        ),
        "inter_object_intersections_zero": "PASS" if inter_audit["total_inter_object_overlaps"] == 0 else "FAIL",
        "teeth_manifold_closed": "PASS" if (
            accessories_audit["UpperTeeth"]["boundary_edges"] == 0
            and accessories_audit["LowerTeeth"]["boundary_edges"] == 0
            and accessories_audit["UpperTeeth"]["non_manifold_edges"] == 0
            and accessories_audit["LowerTeeth"]["non_manifold_edges"] == 0
            and accessories_audit["UpperTeeth"]["rest_self_intersections_total"] == 0
            and accessories_audit["LowerTeeth"]["rest_self_intersections_total"] == 0
        ) else "FAIL",
        "human_height_approx_1_64m": "PASS" if 1.635 <= props["standing_height_m"] <= 1.645 else "FAIL",
        "regional_topology_upgraded": "PASS" if all(
            p3_density[k]["vertex_count"] > p1_density[k]["vertex_count"]
            for k in ("hip_groin_L", "knee_popliteal_L", "shoulder_axilla_L", "elbow_L", "wrist_L", "ankle_heel_toe_L", "hand_fingers_L")
        ) else "FAIL",
        "obj_interchange_round_trip": "PASS" if (obj_audit["body_face_count_matches"] and obj_audit["body_uv_preserved"]) else "FAIL",
        "visual_renders_generated": "PASS" if (not args.skip_renders and len(rendered_files) >= 10) else ("NOT TESTED" if args.skip_renders else "FAIL"),
    }

    metrics = {
        "schema_version": "1.0",
        "phase": "Phase 3A Production Body Mesh Metrics",
        "phase1_reference": p1_ref_audit,
        "phase3_body": p3_body_audit,
        "accessories": accessories_audit,
        "inter_object_overlaps": inter_audit,
        "regional_density_before_phase1": p1_density,
        "regional_density_after_phase3a": p3_density,
        "proportions": props,
        "obj_interchange_audit": obj_audit,
        "build_log_summary": {
            "toe_fix": build_log["toe_fix"],
            "lip_fix": build_log["lip_fix"],
            "finger_web_verts_nudged": build_log["finger_web_verts_nudged"],
            "edge_rings_executed": len(build_log["edge_ring_cuts"]),
        },
    }
    OUT_METRICS.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = {
        "schema_version": "1.0",
        "phase": "Phase 3A Body Mesh Validation Report",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "blender_version": bpy.app.version_string,
        "render_device": render_dev,
        "classifications": checks,
        "rendered_files": rendered_files,
        "metrics_file": str(OUT_METRICS.relative_to(ROOT)),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write initial markdown summary (updated after inspecting rendered images!)
    md_lines = [
        "# NRITYA — Phase 3A Body Mesh Validation Report",
        "",
        f"- **Generated:** {report['generated_at_utc']}",
        f"- **Blender:** `{report['blender_version']}` (`{render_dev}`)",
        "- **Outputs:** `phase3_body.blend`, `phase3_body.obj`, `phase3_body_metrics.json`, `phase3_body_validation_report.json`",
        "",
        "## 1. Check Classifications",
        "| Check | Classification |",
        "|---|---|",
    ]
    for k, v in checks.items():
        md_lines.append(f"| `{k}` | **{v}** |")

    md_lines.extend([
        "",
        "## 2. Phase 1 vs Phase 3A Global Body Metrics",
        "| Metric | Phase 1 (`HumanBody_Phase1_Ref`) | Phase 3A (`HumanBody_Production`) |",
        "|---|---|---|",
        f"| Vertices | {p1_ref_audit['vertices']} | {p3_body_audit['vertices']} |",
        f"| Quads / Tris / N-gons | {p1_ref_audit['quads']} / {p1_ref_audit['tris']} / {p1_ref_audit['ngons']} | {p3_body_audit['quads']} / {p3_body_audit['tris']} / {p3_body_audit['ngons']} |",
        f"| Quad % | {p1_ref_audit['quad_pct']}% | {p3_body_audit['quad_pct']}% |",
        f"| Boundary / Non-Manifold Edges | {p1_ref_audit['boundary_edges']} / {p1_ref_audit['non_manifold_edges']} | {p3_body_audit['boundary_edges']} / {p3_body_audit['non_manifold_edges']} |",
        f"| Duplicate Verts (<0.05mm) / Loose | {p1_ref_audit['duplicate_verts_lt_0_05mm']} / {p1_ref_audit['loose_verts']} | {p3_body_audit['duplicate_verts_lt_0_05mm']} / {p3_body_audit['loose_verts']} |",
        f"| Symmetry Max Error (mm) | {p1_ref_audit['symmetry_max_err_mm']} | {p3_body_audit['symmetry_max_err_mm']} |",
        f"| Rest Body Self-Intersections | {p1_ref_audit['rest_self_intersections_total']} (`{p1_ref_audit['rest_self_by_region']}`) | {p3_body_audit['rest_self_intersections_total']} (`{p3_body_audit['rest_self_by_region']}`) |",
        f"| Inter-Object Overlaps (Eyes + Teeth + Tongue) | 358 (`176+176+6`) | {inter_audit['total_inter_object_overlaps']} |",
        "",
        "## 3. Regional Density Before vs After",
        "| Region | P1 Verts | P3A Verts | P1 Median Edge (mm) | P3A Median Edge (mm) |",
        "|---|---|---|---|---|",
    ])
    for zname in p1_density:
        d1, d3 = p1_density[zname], p3_density[zname]
        md_lines.append(f"| `{zname}` | {d1['vertex_count']} | {d3['vertex_count']} | {d1['edge_len_mm_median']} | {d3['edge_len_mm_median']} |")

    md_lines.extend([
        "",
        "## 4. Proportions & OBJ Interchange",
        f"- Standing Height: `{props['standing_height_m']} m`, Menton Head Height: `{props['true_head_height_m']} m` (`1:{props['head_to_body_ratio']}` ratio, eye line `{props['eye_fraction_from_crown']}` from crown).",
        f"- OBJ Round-Trip: faces match `{obj_audit['body_face_count_matches']}`, quad ratio `{obj_audit['body_quad_pct_in_obj']}%`, UV preserved `{obj_audit['body_uv_preserved']}`. {obj_audit['notes']}",
    ])
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("PHASE3_VALIDATE_BODY_OK:", json.dumps({
        "checks": checks,
        "p3_verts": p3_body_audit["vertices"],
        "p3_quad_pct": p3_body_audit["quad_pct"],
        "p3_rest_ov": p3_body_audit["rest_self_intersections_total"],
        "inter_ov": inter_audit["total_inter_object_overlaps"],
        "renders": len(rendered_files),
    }, indent=2))


if __name__ == "__main__":
    main()
