"""Phase 3C.2 Part A — Independent Shoulder & Axilla Deformation Audit (90, 120, 140, 160 deg + Srija f086).

Independently evaluates `phase3c1_dancer.blend` and `phase3c1_retarget_04_srija_jathi_sequence.blend`
WITHOUT trusting Phase 3C.1 summaries. Audits scapula/clavicle participation, exact worst
stretched/compressed edges and triangle area distortion, PSD activation values, BVH self-overlap
around shoulder/axilla/chest/arm, and renders diagnostic multi-angle close-ups.

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3c2_audit_shoulder.py"
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_pose_tests import _aim_fk, _reset_rig  # noqa: E402
from phase3c1_psd_math import apply_axilla_psd_keys  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
P3C1_DIR = EXP_DIR / "phase3c1"
P3C2_DIR = EXP_DIR / "phase3c2"
TMP_SH_DIR = ROOT / "data" / "tmp" / "experimental" / "phase3c2" / "shoulder_audit"

IN_DANCER = P3C1_DIR / "phase3c1_dancer.blend"
IN_SRIJA = P3C1_DIR / "phase3c1_retarget_04_srija_jathi_sequence.blend"


def _set_elev_pose(ctrl: bpy.types.Object, deg_from_plumb: float, clavicle_mode: str = "phase3_formula") -> None:
    _reset_rig(ctrl)
    if clavicle_mode == "phase3_formula":
        sh_deg = max(0.0, (deg_from_plumb - 48.0) * 0.25)
    elif clavicle_mode == "zero":
        sh_deg = 0.0
    elif clavicle_mode == "anatomical_sr":
        # Scapulohumeral rhythm ~2:1 past 30 deg -> clavicle contributes ~1/3 total elevation above 45 deg
        sh_deg = max(0.0, (deg_from_plumb - 45.0) * 0.30)
    else:
        sh_deg = 0.0
    for s, sx in (("L", 1.0), ("R", -1.0)):
        pb_sh = ctrl.pose.bones[f"shoulder.{s}"]
        pb_sh.rotation_mode = "XYZ"
        pb_sh.rotation_euler = (math.radians(sh_deg), 0.0, 0.0)
        bpy.context.view_layer.update()
        rad = math.radians(deg_from_plumb)
        tgt_dir = Vector((sx * math.sin(rad), -0.03, -math.cos(rad))).normalized()
        _aim_fk(ctrl, f"upper_arm_fk.{s}", tgt_dir, twist_deg=0.0)
    bpy.context.view_layer.update()


def _setup_lighting_and_cam(scene: bpy.types.Scene) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs:
        prefs.preferences.compute_device_type = "CUDA"
        prefs.preferences.get_devices()
        for dev in prefs.preferences.devices:
            if dev.type in {"CUDA", "OPTIX"}:
                dev.use = True
                scene.cycles.device = "CYCLES" if False else "GPU"
    scene.cycles.samples = 24
    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    scene.render.image_settings.file_format = "PNG"
    if scene.world and scene.world.node_tree:
        bg = scene.world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = (0.14, 0.15, 0.18, 1.0)
            bg.inputs[1].default_value = 0.85
    # Add neutral diagnostic fill + rim light if missing
    if "P3C2_Fill" not in bpy.data.objects:
        ld = bpy.data.lights.new("P3C2_Fill", type="AREA")
        ld.energy = 260.0
        ld.size = 1.6
        lo = bpy.data.objects.new("P3C2_Fill", ld)
        scene.collection.objects.link(lo)
        lo.location = (0.75, -1.85, 1.10)
        lo.rotation_euler = (Vector((0.0, 0.0, 1.25)) - lo.location).to_track_quat("-Z", "Y").to_euler()
    if "P3C2_AxillaBounce" not in bpy.data.objects:
        ld2 = bpy.data.lights.new("P3C2_AxillaBounce", type="AREA")
        ld2.energy = 120.0
        ld2.size = 1.2
        lo2 = bpy.data.objects.new("P3C2_AxillaBounce", ld2)
        scene.collection.objects.link(lo2)
        lo2.location = (0.45, -1.05, 0.55)
        lo2.rotation_euler = (Vector((0.16, -0.02, 1.26)) - lo2.location).to_track_quat("-Z", "Y").to_euler()


def _render_view(scene: bpy.types.Scene, name: str, loc: tuple[float, float, float], tgt: tuple[float, float, float], lens: float, outp: Path) -> None:
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    co = bpy.data.objects.new(name, cd)
    scene.collection.objects.link(co)
    co.location = Vector(loc)
    co.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    scene.camera = co
    scene.render.filepath = str(outp)
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(co, do_unlink=True)
    bpy.data.cameras.remove(cd, do_unlink=True)


def _classify_shoulder_subzone(p: np.ndarray) -> str:
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    ax = abs(x)
    if ax < 0.08:
        return "upper_chest_scapula_medial"
    if z > 1.32:
        return "acromial_deltoid_top"
    if y < -0.045:
        return "anterior_axillary_pectoral"
    if y > 0.025:
        return "posterior_axillary_latissimus"
    if z < 1.23:
        return "inferior_axillary_floor"
    return "mid_glenohumeral_deltoid"


def _top_weights_for_vertex(body: bpy.types.Object, vg_names: dict[int, str], vi: int) -> list[tuple[str, float]]:
    items = [(vg_names[g.group], round(float(g.weight), 4)) for g in body.data.vertices[vi].groups if g.weight > 1e-4]
    items.sort(key=lambda x: -x[1])
    return items[:4]


def _audit_current_pose(
    label: str,
    ctrl: bpy.types.Object,
    exp: bpy.types.Object,
    body: bpy.types.Object,
    rest_coords: np.ndarray,
    eidx: np.ndarray,
    rest_lens: np.ndarray,
    fidx: list[list[int]],
    rest_areas: np.ndarray,
    vg_names: dict[int, str],
    face_region_labels: list[str],
    shoulder_face_mask: np.ndarray,
    render_tag: str | None = None,
) -> dict[str, Any]:
    deps = bpy.context.evaluated_depsgraph_get()
    body_eval = body.evaluated_get(deps)
    mesh = body_eval.to_mesh()
    n_verts = len(mesh.vertices)
    def_coords = np.empty((n_verts, 3), dtype=np.float64)
    mesh.vertices.foreach_get("co", def_coords.ravel())
    mw = np.array(body.matrix_world, dtype=np.float64)
    def_w = (mw[:3, :3] @ def_coords.T).T + mw[:3, 3]

    cur_lens = np.linalg.norm(def_w[eidx[:, 1]] - def_w[eidx[:, 0]], axis=1)
    ratios = cur_lens / np.maximum(rest_lens, 1e-8)

    # Triangle / poly area distortion
    cur_areas = np.array([float(p.area) for p in mesh.polygons], dtype=np.float64)
    area_ratios = cur_areas / np.maximum(rest_areas, 1e-10)
    body_eval.to_mesh_clear()

    # Kinematics summary
    trunk_down = (exp.pose.bones["DEF-spine"].head - exp.pose.bones["DEF-spine.003"].tail).normalized()
    arm_elev: dict[str, float] = {}
    clav_lift: dict[str, float] = {}
    for s in ("L", "R"):
        ua = (exp.pose.bones[f"DEF-forearm.{s}"].head - exp.pose.bones[f"DEF-upper_arm.{s}"].head).normalized()
        arm_elev[s] = round(math.degrees(ua.angle(trunk_down, 0.0)), 2)
        sh_rest = (exp.data.bones[f"DEF-shoulder.{s}"].tail_local - exp.data.bones[f"DEF-shoulder.{s}"].head_local).normalized()
        sh_cur = (exp.pose.bones[f"DEF-shoulder.{s}"].tail - exp.pose.bones[f"DEF-shoulder.{s}"].head).normalized()
        # signed vertical elevation change in world
        clav_lift[s] = round(math.degrees(math.asin(max(-1.0, min(1.0, float(sh_cur.z)))) - math.asin(max(-1.0, min(1.0, float(sh_rest.z))))), 2)

    sk = body.data.shape_keys
    psd_active = {kb.name: round(float(kb.value), 5) for kb in sk.key_blocks if kb.name != "Basis"} if sk else {}

    # Shoulder-ROI edges (rest |x|>=0.04, z in [1.02, 1.44])
    rest_mid = 0.5 * (rest_coords[eidx[:, 0]] + rest_coords[eidx[:, 1]])
    sh_roi_mask = (np.abs(rest_mid[:, 0]) >= 0.04) & (rest_mid[:, 2] >= 1.02) & (rest_mid[:, 2] <= 1.44)
    sh_indices = np.flatnonzero(sh_roi_mask)
    sh_ratios = ratios[sh_indices]

    order_hi = sh_indices[np.argsort(-sh_ratios)[:12]]
    top_stretched: list[dict[str, Any]] = []
    for ei in order_hi:
        v0, v1 = int(eidx[ei, 0]), int(eidx[ei, 1])
        rmid = rest_mid[ei]
        dmid = 0.5 * (def_w[v0] + def_w[v1])
        top_stretched.append({
            "edge_idx": int(ei),
            "ratio": round(float(ratios[ei]), 4),
            "rest_len_mm": round(float(rest_lens[ei]) * 1000.0, 2),
            "def_len_mm": round(float(cur_lens[ei]) * 1000.0, 2),
            "subzone": _classify_shoulder_subzone(rmid),
            "rest_mid": [round(float(c), 4) for c in rmid],
            "def_mid": [round(float(c), 4) for c in dmid],
            "v0_weights": _top_weights_for_vertex(body, vg_names, v0),
            "v1_weights": _top_weights_for_vertex(body, vg_names, v1),
        })

    order_lo = sh_indices[np.argsort(sh_ratios)[:8]]
    top_compressed: list[dict[str, Any]] = []
    for ei in order_lo:
        v0, v1 = int(eidx[ei, 0]), int(eidx[ei, 1])
        top_compressed.append({
            "edge_idx": int(ei),
            "ratio": round(float(ratios[ei]), 4),
            "subzone": _classify_shoulder_subzone(rest_mid[ei]),
            "rest_mid": [round(float(c), 4) for c in rest_mid[ei]],
        })

    # BVH non-adjacent shoulder self-overlap
    verts_list = [Vector((float(c[0]), float(c[1]), float(c[2]))) for c in def_w]
    bvh = BVHTree.FromPolygons(verts_list, fidx, all_triangles=False)
    ov_pairs = bvh.overlap(bvh)
    adj_sets = [set(f) for f in fidx]
    sh_ov_minor = 0
    sh_ov_visible = 0
    seen_pairs: set[tuple[int, int]] = set()
    bm = bmesh.new()
    for c in def_w:
        bm.verts.new(Vector((float(c[0]), float(c[1]), float(c[2]))))
    bm.verts.ensure_lookup_table()
    for f in fidx:
        try:
            bm.faces.new([bm.verts[i] for i in f])
        except ValueError:
            pass
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    for f0, f1 in ov_pairs:
        if f0 >= f1:
            continue
        if not (shoulder_face_mask[f0] or shoulder_face_mask[f1]):
            continue
        if adj_sets[f0] & adj_sets[f1]:
            continue
        pair = (f0, f1)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        # Estimate signed penetration depth along opposing face normal
        fa = bm.faces[f0]
        fb = bm.faces[f1]
        depth0 = min(float((v.co - fa.calc_center_median()).dot(-fa.normal)) for v in fb.verts)
        depth1 = min(float((v.co - fb.calc_center_median()).dot(-fb.normal)) for v in fa.verts)
        pen_mm = max(depth0, depth1, 0.0) * 1000.0
        if pen_mm >= 1.5:
            sh_ov_visible += 1
        elif pen_mm >= 0.3:
            sh_ov_minor += 1
    bm.free()

    # Check inferior axilla pocket metric: vertices under left axilla rest box
    # x in [0.09, 0.19], y in [-0.08, 0.06], z in [1.14, 1.28]: check z min and downward sag relative to glenohumeral head
    sh_head_L = np.array(exp.pose.bones["DEF-upper_arm.L"].head, dtype=np.float64)
    ax_box = (rest_coords[:, 0] >= 0.09) & (rest_coords[:, 0] <= 0.19) & (np.abs(rest_coords[:, 1]) <= 0.08) & (rest_coords[:, 2] >= 1.14) & (rest_coords[:, 2] <= 1.28)
    ax_def_z_rel = def_w[ax_box, 2] - sh_head_L[2]

    renders: dict[str, str] = {}
    if render_tag:
        scene = bpy.context.scene
        _render_view(scene, f"Cam_{render_tag}_ant", (0.56, -0.78, 1.24), (0.14, -0.02, 1.24), 52.0, TMP_SH_DIR / f"{render_tag}_ant_oblique.png")
        _render_view(scene, f"Cam_{render_tag}_side", (0.85, -0.05, 1.26), (0.14, -0.02, 1.26), 55.0, TMP_SH_DIR / f"{render_tag}_lateral.png")
        _render_view(scene, f"Cam_{render_tag}_under", (0.58, -0.45, 0.88), (0.15, -0.02, 1.27), 50.0, TMP_SH_DIR / f"{render_tag}_axilla_underside.png")
        renders = {
            "ant_oblique": str((TMP_SH_DIR / f"{render_tag}_ant_oblique.png").relative_to(ROOT)),
            "lateral": str((TMP_SH_DIR / f"{render_tag}_lateral.png").relative_to(ROOT)),
            "axilla_underside": str((TMP_SH_DIR / f"{render_tag}_axilla_underside.png").relative_to(ROOT)),
        }

    return {
        "label": label,
        "arm_elevation_deg": arm_elev,
        "clavicle_lift_deg": clav_lift,
        "psd_weights": psd_active,
        "global_edge_max_stretch": round(float(ratios.max()), 4),
        "global_edge_p99_stretch": round(float(np.percentile(ratios, 99)), 4),
        "global_edge_min_comp": round(float(ratios.min()), 4),
        "shoulder_roi_edge_max_stretch": round(float(sh_ratios.max()), 4),
        "shoulder_roi_edge_p99_stretch": round(float(np.percentile(sh_ratios, 99)), 4),
        "shoulder_roi_edge_min_comp": round(float(sh_ratios.min()), 4),
        "shoulder_edges_gt_2_0x": int(np.sum(sh_ratios > 2.0)),
        "shoulder_area_max_ratio": round(float(area_ratios[shoulder_face_mask].max()), 4),
        "shoulder_area_min_ratio": round(float(area_ratios[shoulder_face_mask].min()), 4),
        "shoulder_bvh_minor_ge_0_3mm": sh_ov_minor,
        "shoulder_bvh_visible_ge_1_5mm": sh_ov_visible,
        "axilla_pocket_min_dz_below_gh_mm": round(float(ax_def_z_rel.min()) * 1000.0, 2),
        "top_stretched_edges": top_stretched,
        "top_compressed_edges": top_compressed,
        "renders": renders,
    }


def main() -> None:
    P3C2_DIR.mkdir(parents=True, exist_ok=True)
    TMP_SH_DIR.mkdir(parents=True, exist_ok=True)

    # Part 1: Static dancer benchmark (Neutral, 90, 120, 140, 160 + clavicle ablation at 140/160)
    bpy.ops.wm.open_mainfile(filepath=str(IN_DANCER))
    scene = bpy.context.scene
    _setup_lighting_and_cam(scene)
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]
    body = bpy.data.objects["HumanBody_Production"]
    for obj in (ctrl, exp):
        obj.hide_render = True

    _reset_rig(ctrl)
    apply_axilla_psd_keys(body, exp)
    bpy.context.view_layer.update()

    n_verts = len(body.data.vertices)
    rest_coords = np.empty((n_verts, 3), dtype=np.float64)
    body.data.vertices.foreach_get("co", rest_coords.ravel())
    eidx = np.array([[e.vertices[0], e.vertices[1]] for e in body.data.edges], dtype=np.int64)
    rest_lens = np.linalg.norm(rest_coords[eidx[:, 1]] - rest_coords[eidx[:, 0]], axis=1)
    fidx = [list(p.vertices) for p in body.data.polygons]
    rest_areas = np.array([float(p.area) for p in body.data.polygons], dtype=np.float64)
    vg_names = {g.index: g.name for g in body.vertex_groups}

    face_labels: list[str] = []
    sh_face_mask = np.zeros(len(fidx), dtype=bool)
    for fi, verts in enumerate(fidx):
        fc = rest_coords[verts].mean(axis=0)
        face_labels.append(_classify_shoulder_subzone(fc))
        if abs(fc[0]) >= 0.04 and 1.02 <= fc[2] <= 1.44:
            sh_face_mask[fi] = True

    results: list[dict[str, Any]] = []
    configs = [
        ("neutral_apose", 42.5, "zero", "p3c1_u01_neutral", False),
        ("elev_90_phase3_clav", 90.0, "phase3_formula", "p3c1_90deg", True),
        ("elev_120_phase3_clav", 120.0, "phase3_formula", "p3c1_120deg", True),
        ("elev_140_phase3_clav", 140.0, "phase3_formula", "p3c1_140deg", True),
        ("elev_160_phase3_clav", 160.0, "phase3_formula", "p3c1_160deg", True),
        ("elev_140_zero_clav_ablation", 140.0, "zero", None, False),
        ("elev_160_anat30_clav_ablation", 160.0, "anatomical_sr", None, False),
    ]
    for cfg_name, deg, clav_m, rtag, is_reset_first in configs:
        if cfg_name == "neutral_apose":
            _reset_rig(ctrl)
        else:
            _set_elev_pose(ctrl, deg, clavicle_mode=clav_m)
        apply_axilla_psd_keys(body, exp)
        bpy.context.view_layer.update()
        results.append(
            _audit_current_pose(
                cfg_name, ctrl, exp, body, rest_coords, eidx, rest_lens, fidx, rest_areas, vg_names, face_labels, sh_face_mask, rtag
            )
        )

    # Part 2: Actual Phase 3C.1 Srija f086 (~160 deg overhead right/left asymmetry!)
    bpy.ops.wm.open_mainfile(filepath=str(IN_SRIJA))
    scene_s = bpy.context.scene
    _setup_lighting_and_cam(scene_s)
    ctrl_s = bpy.data.objects["Nritya_Control_Rig"]
    exp_s = bpy.data.objects["Nritya_Export_Skeleton"]
    body_s = bpy.data.objects["HumanBody_Production"]
    for obj in (ctrl_s, exp_s):
        obj.hide_render = True
    scene_s.frame_set(86)
    bpy.context.view_layer.update()
    vg_s = {g.index: g.name for g in body_s.vertex_groups}
    srija_f86 = _audit_current_pose(
        "phase3c1_04_srija_f086", ctrl_s, exp_s, body_s, rest_coords, eidx, rest_lens, fidx, rest_areas, vg_s, face_labels, sh_face_mask, "p3c1_srija_f086"
    )
    # Record exact control bone Euler/quat for Srija f086 shoulders & upper arms
    srija_f86["ctrl_bones"] = {
        bn: {
            "euler_deg": [round(math.degrees(x), 2) for x in ctrl_s.pose.bones[bn].matrix_basis.to_euler()],
        }
        for bn in ("shoulder.L", "shoulder.R", "upper_arm_fk.L", "upper_arm_fk.R", "chest", "spine_fk.003")
        if bn in ctrl_s.pose.bones
    }

    report = {
        "schema_version": "1.0",
        "phase": "Phase 3C.2 Part A — Independent Shoulder & Axilla Audit",
        "static_pose_audits": results,
        "srija_f086_audit": srija_f86,
    }
    out_json = P3C2_DIR / "phase3c2_shoulder_audit.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Compact console summary
    for row in results + [srija_f86]:
        print(
            f"[SHOULDER AUDIT] {row['label']}: arm={row['arm_elevation_deg']} clav={row['clavicle_lift_deg']} "
            f"sh_max={row['shoulder_roi_edge_max_stretch']}x gt2x={row['shoulder_edges_gt_2_0x']} "
            f"sh_min_comp={row['shoulder_roi_edge_min_comp']}x area=[{row['shoulder_area_min_ratio']}, {row['shoulder_area_max_ratio']}] "
            f"bvh_vis={row['shoulder_bvh_visible_ge_1_5mm']} pocket_dz={row['axilla_pocket_min_dz_below_gh_mm']}mm"
        )
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()

