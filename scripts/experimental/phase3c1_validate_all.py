"""Phase 3C.1 Part A, B, C, D & F Blender Validation Suite (20-Pose + GLB Morph Export + 600-Frame Regression).

Evaluates the refined Phase 3C.1 character (`phase3c1_dancer.blend`) and refined 4-clip animations
(`phase3c1_retarget_01..04.blend`) against immutable baselines (`phase3_skin_deformation_report.json`,
`phase3_full_motion_regression.json`, and untouched `phase4_2_retarget_01..04.blend`):

  - Part A+B: All 20 standard Bharatanatyam poses with PSD active + anatomical Pataka/Tripataka mudra fixes,
    sub-classifying BVH self-intersections (`grazing <0.30mm`, `minor 0.30-1.50mm`,
    `visible 1.50-4.00mm`, `severe >=4.00mm`) overall and by `shoulder_axilla` / `hand_fingers`.
  - GLB Export & Round-Trip: Exports `phase3c1_dancer_test.glb` containing 75 DEF joints + all 4
    `PSD_Axilla_*` glTF morph targets + unified 9-pose parity animation (`export_animation_mode='SCENE'`),
    re-imports cleanly into Blender, and saves `phase3c1_blender_parity_reference.json` with expected morph weights.
  - Part D: Evaluates ALL 600 frames (`150 x 4 @ 30 FPS`) of `phase3c1_retarget_01..04.blend`:
    regional & global stretch, categorized BVH overlaps (shoulder, hand, knee, bimanual), floor penetration,
    planted-stance & transition-window foot skating, aerial peak preservation, knee flexion correlation vs Phase 4.2,
    root trajectory continuity, wrist/finger consistency, and ranked Top-30 defect frames.
  - Optional `--render`: Renders all 600 EEVEE frames into 4 full-length MP4s (`phase3c1_clip_01..04_regression.mp4`)
    plus Top-30 individual defect PNGs under `data/tmp/experimental/phase3c1/worst30/`.

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3c1_validate_all.py" -- --skip-renders
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3c1_validate_all.py" -- --render
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_deformation_tests import (  # noqa: E402
    PARITY_PROBE_SPEC,
    _classify_rest_region,
    _measure_deformed_pose,
    _render_cam,
)
from phase3_motion_regression import (  # noqa: E402
    _encode_mp4,
    _evaluate_frame_metrics,
    _knee_flexion_deg,
    _sample_phase42_clip,
    _setup_scene_for_regression,
    _summarize_percentiles,
)
from phase3_pose_library import PART_C_PARITY_POSE_IDS, build_pose_specs  # noqa: E402
from phase3_pose_tests import _compute_hand_rest_axes, _curl_finger, _reset_rig  # noqa: E402
from phase3c1_psd_math import apply_axilla_psd_keys  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
PHASE3C1_DIR = EXP_DIR / "phase3c1"
TMP_DIR = ROOT / "data" / "tmp" / "experimental" / "phase3c1"
CLIP_RENDERS_DIR = TMP_DIR / "clip_renders"
WORST30_DIR = TMP_DIR / "worst30"

IN_DANCER_BLEND = PHASE3C1_DIR / "phase3c1_dancer.blend"
OUT_GLB = PHASE3C1_DIR / "phase3c1_dancer_test.glb"
OUT_PARITY_REF = PHASE3C1_DIR / "phase3c1_blender_parity_reference.json"
OUT_20POSE_JSON = PHASE3C1_DIR / "phase3c1_20pose_and_glb_validation.json"
OUT_FULL_REG_JSON = PHASE3C1_DIR / "phase3c1_full_motion_regression.json"
OUT_DEFECTS_JSON = PHASE3C1_DIR / "phase3c1_motion_defect_frames.json"

BASE_20POSE_JSON = PHASE3_DIR / "phase3_skin_deformation_report.json"
BASE_FULL_REG_JSON = PHASE3_DIR / "phase3_full_motion_regression.json"

REFINED_CLIPS = [
    (
        "01_nattadavu_araimandi",
        "phase3c1_clip_01_regression.mp4",
        EXP_DIR / "phase4_2_retarget_01_nattadavu_araimandi.blend",
        PHASE3C1_DIR / "phase3c1_retarget_01_nattadavu_araimandi.blend",
    ),
    (
        "02_kudithu_mettu",
        "phase3c1_clip_02_regression.mp4",
        EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend",
        PHASE3C1_DIR / "phase3c1_retarget_02_kudithu_mettu.blend",
    ),
    (
        "03_thaiyathaihi_combined",
        "phase3c1_clip_03_regression.mp4",
        EXP_DIR / "phase4_2_retarget_03_thaiyathaihi_combined.blend",
        PHASE3C1_DIR / "phase3c1_retarget_03_thaiyathaihi_combined.blend",
    ),
    (
        "04_srija_jathi_sequence",
        "phase3c1_clip_04_regression.mp4",
        EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend",
        PHASE3C1_DIR / "phase3c1_retarget_04_srija_jathi_sequence.blend",
    ),
]

ANCHORED_STATES = {"FULL_PLANTED", "BALL_CONTACT", "HEEL_CONTACT"}


def _blender_to_gltf(v: Vector) -> list[float]:
    return [round(float(v.x), 6), round(float(v.z), 6), round(float(-v.y), 6)]


def _apply_phase3c1_pose_override(pid: str, fn: Any, ctrl: bpy.types.Object, exp: bpy.types.Object, body: bpy.types.Object) -> dict[str, float]:
    """Run pose callback + Part B mudra overrides (`U09`/`U10`) + Part A PSD evaluation."""
    fn()
    if pid in ("U09_pataka_arm", "U10_tripataka_arm"):
        for s in ("L", "R"):
            _curl_finger(ctrl, "thumb", s, (14.0, 8.0, 4.0), splay_deg=14.0)
        if pid == "U10_tripataka_arm":
            for s in ("L", "R"):
                _curl_finger(ctrl, "f_ring", s, (45.0, 70.0, 25.0), splay_deg=0.0)
    bpy.context.view_layer.update()
    psd_vals = apply_axilla_psd_keys(body, exp)
    bpy.context.view_layer.update()
    return psd_vals


def _classify_bvh_overlaps(
    body_obj: bpy.types.Object,
    face_vsets: list[set[int]],
    face_zones: list[str],
    face_is_L: list[bool],
    face_is_R: list[bool],
) -> dict[str, Any]:
    """Evaluate categorized BVH self-intersections cleanly (`grazing/minor/visible/severe`)."""
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    eb = body_obj.evaluated_get(deps)
    bm = bmesh.new()
    bm.from_mesh(eb.data)
    bm.faces.ensure_lookup_table()
    fc = [f.calc_center_median() for f in bm.faces]
    fn = [f.normal for f in bm.faces]
    bvh = BVHTree.FromBMesh(bm)

    buckets = {"grazing_lt_0_30mm": 0, "minor_0_30_to_1_50mm": 0, "visible_1_50_to_4_00mm": 0, "severe_ge_4_00mm": 0}
    by_region = {"shoulder_axilla": 0, "hand_fingers": 0, "knee_popliteal": 0, "other": 0}
    hand_visible_or_severe = 0
    bimanual_LR_hand = 0

    for f1, f2 in bvh.overlap(bvh):
        if f1 >= f2 or (face_vsets[f1] & face_vsets[f2]):
            continue
        diff = fc[f2] - fc[f1]
        d_mm = max(abs(float(diff.dot(fn[f1]))), abs(float(diff.dot(fn[f2])))) * 1000.0
        if d_mm < 0.30:
            buckets["grazing_lt_0_30mm"] += 1
            continue
        if d_mm < 1.50:
            buckets["minor_0_30_to_1_50mm"] += 1
        elif d_mm < 4.00:
            buckets["visible_1_50_to_4_00mm"] += 1
        else:
            buckets["severe_ge_4_00mm"] += 1

        z1, z2 = face_zones[f1], face_zones[f2]
        if "hand_fingers" in (z1, z2) or (z1 == "elbow_forearm" and "hand_fingers" in (z1, z2)):
            by_region["hand_fingers"] += 1
            if d_mm >= 1.50:
                hand_visible_or_severe += 1
            if (face_is_L[f1] and face_is_R[f2]) or (face_is_R[f1] and face_is_L[f2]):
                bimanual_LR_hand += 1
        elif "shoulder_axilla" in (z1, z2):
            by_region["shoulder_axilla"] += 1
        elif "knee_popliteal" in (z1, z2):
            by_region["knee_popliteal"] += 1
        else:
            by_region["other"] += 1

    bm.free()
    return {
        "total_ge_0_30mm": buckets["minor_0_30_to_1_50mm"] + buckets["visible_1_50_to_4_00mm"] + buckets["severe_ge_4_00mm"],
        "severity_buckets": buckets,
        "by_region_ge_0_30mm": by_region,
        "hand_visible_or_severe_ge_1_50mm": hand_visible_or_severe,
        "bimanual_LR_hand_ge_0_30mm": bimanual_LR_hand,
    }


def _export_glb_and_verify_roundtrip(
    ctrl: bpy.types.Object,
    exp: bpy.types.Object,
    body_obj: bpy.types.Object,
    submeshes: list[bpy.types.Object],
    hand_axes: dict[str, Any],
    probe_vert_indices: dict[str, int],
) -> dict[str, Any]:
    """Bake 9 parity poses via visual_keying + PSD shape keys into `phase3c1_dancer_test.glb` and verify round-trip."""
    scene = bpy.context.scene
    n_parity = len(PART_C_PARITY_POSE_IDS)
    scene.render.fps = 24
    scene.frame_start = 0
    scene.frame_end = n_parity - 1

    if ctrl.animation_data is None:
        ctrl.animation_data_create()
    ctrl_act = bpy.data.actions.new(name="Phase3C1_TmpCtrlParity")
    ctrl.animation_data.action = ctrl_act

    sk = body_obj.data.shape_keys
    if sk.animation_data is None:
        sk.animation_data_create()
    sk_act = bpy.data.actions.new(name="Phase3C1_ParityMorphs")
    sk.animation_data.action = sk_act

    specs_by_id = {pid: fn for pid, _, fn, _, _ in build_pose_specs(ctrl, exp, hand_axes)}
    parity_poses: list[dict[str, Any]] = []

    for f_idx, pid in enumerate(PART_C_PARITY_POSE_IDS):
        scene.frame_set(f_idx)
        _reset_rig(ctrl)
        psd_vals = _apply_phase3c1_pose_override(pid, specs_by_id[pid], ctrl, exp, body_obj)

        for pb in ctrl.pose.bones:
            pb.keyframe_insert(data_path="location", frame=f_idx)
            if pb.rotation_mode == "QUATERNION":
                pb.keyframe_insert(data_path="rotation_quaternion", frame=f_idx)
            else:
                pb.keyframe_insert(data_path="rotation_euler", frame=f_idx)
            pb.keyframe_insert(data_path="scale", frame=f_idx)

        for kname, wval in psd_vals.items():
            if kname in sk.key_blocks:
                sk.key_blocks[kname].value = float(wval)
                sk.key_blocks[kname].keyframe_insert(data_path="value", frame=f_idx)

        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        eb = body_obj.evaluated_get(deps)
        bones_gltf = {pb.name: _blender_to_gltf(exp.matrix_world @ pb.head) for pb in exp.pose.bones}
        probes_gltf = {
            pname: _blender_to_gltf(eb.matrix_world @ eb.data.vertices[vi].co)
            for pname, vi in probe_vert_indices.items()
        }
        parity_poses.append({
            "frame": f_idx,
            "pose_id": pid,
            "psd_weights": {k: round(float(v), 5) for k, v in psd_vals.items()},
            "bones_gltf_m": bones_gltf,
            "probe_verts_gltf_m": probes_gltf,
        })

    # Visually bake all 75 DEF pose bones from Rigify constraints cleanly onto `Nritya_Export_Skeleton`!
    if exp.animation_data is None:
        exp.animation_data_create()
    exp.animation_data.action = None
    bpy.ops.object.select_all(action="DESELECT")
    exp.select_set(True)
    bpy.context.view_layer.objects.active = exp
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.nla.bake(
        frame_start=0,
        frame_end=n_parity - 1,
        only_selected=False,
        visual_keying=True,
        clear_constraints=True,
        bake_types={"POSE"},
    )
    bpy.ops.object.mode_set(mode="OBJECT")
    if exp.animation_data and exp.animation_data.action:
        exp.animation_data.action.name = "Phase3C1_ParityPoses"

    # Remove control rig & stale temporary actions cleanly before exporting GLB
    bpy.data.objects.remove(ctrl, do_unlink=True)
    keep_acts = {exp.animation_data.action, sk.animation_data.action}
    for rem_act in list(bpy.data.actions):
        if rem_act not in keep_acts:
            bpy.data.actions.remove(rem_act, do_unlink=True)
    bpy.context.view_layer.update()

    if OUT_GLB.exists():
        OUT_GLB.unlink()
    scene.frame_set(0)
    bpy.ops.object.select_all(action="DESELECT")
    exp.select_set(True)
    body_obj.select_set(True)
    for sm in submeshes:
        sm.select_set(True)
    bpy.context.view_layer.objects.active = exp

    bpy.ops.export_scene.gltf(
        filepath=str(OUT_GLB),
        export_format="GLB",
        use_selection=True,
        export_def_bones=False,
        export_skins=True,
        export_all_influences=False,
        export_normals=True,
        export_materials="EXPORT",
        export_animations=True,
        export_animation_mode="SCENE",
        export_nla_strips_merged_animation_name="Phase3C1_ParityPoses",
        export_bake_animation=True,
        export_frame_range=True,
        export_anim_single_armature=False,
        export_morph=True,
        export_morph_normal=True,
        export_morph_animation=True,
        export_apply=False,
    )

    OUT_PARITY_REF.write_text(
        json.dumps({"schema_version": "1.0", "fps": 24, "poses": parity_poses}, indent=2),
        encoding="utf-8",
    )

    # Binary glTF inspection (skin joints, JOINTS_1 overflow, morph targets & weight tracks)
    raw = OUT_GLB.read_bytes()
    magic, _ver, total_len = struct.unpack("<III", raw[:12])
    json_len, _ = struct.unpack("<II", raw[12:20])
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    skin0 = gltf["skins"][0]
    body_prim = next(m["primitives"][0] for m in gltf["meshes"] if "HumanBody" in m.get("name", ""))
    body_targets = body_prim.get("targets", [])
    has_j1 = "JOINTS_1" in body_prim.get("attributes", {})
    anims = gltf.get("animations", [])
    anim_paths = sorted({ch.get("target", {}).get("path", "") for a in anims for ch in a.get("channels", [])})

    # Re-import round-trip parity verification in fresh Blender scene!
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(OUT_GLB))
    bpy.context.scene.render.fps = 24
    imp_exp = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    imp_body = next(o for o in bpy.data.objects if o.type == "MESH" and "HumanBody" in o.name)
    imp_sk = imp_body.data.shape_keys

    # Match frame 0 rest probes onto reimported body
    bpy.context.scene.frame_set(0)
    deps0 = bpy.context.evaluated_depsgraph_get()
    eb0 = imp_body.evaluated_get(deps0)
    kd_imp = KDTree(len(eb0.data.vertices))
    for vi, v in enumerate(eb0.data.vertices):
        kd_imp.insert(eb0.matrix_world @ v.co, vi)
    kd_imp.balance()
    imp_probe_map: dict[str, int] = {}
    for pname, gltf_pt in parity_poses[0]["probe_verts_gltf_m"].items():
        # Three/glTF (X, Y_up, Z_fwd) -> Blender Z-up on reimport is handled cleanly into Blender coords (`(X, -Z, Y)`)
        b_pt = Vector((gltf_pt[0], -gltf_pt[2], gltf_pt[1]))
        imp_probe_map[pname] = int(kd_imp.find(b_pt)[1])

    max_bone_err_mm = 0.0
    max_vert_err_mm = 0.0
    for pinfo in parity_poses:
        bpy.context.scene.frame_set(pinfo["frame"])
        deps_f = bpy.context.evaluated_depsgraph_get()
        deps_f.update()
        eb_f = imp_body.evaluated_get(deps_f)
        for bname, gpos in pinfo["bones_gltf_m"].items():
            ipb = imp_exp.pose.bones.get(bname)
            if ipb is not None:
                p_b = imp_exp.matrix_world @ ipb.head
                exp_b = Vector((gpos[0], -gpos[2], gpos[1]))
                max_bone_err_mm = max(max_bone_err_mm, float((p_b - exp_b).length) * 1000.0)
        for pname, gpos in pinfo["probe_verts_gltf_m"].items():
            vi = imp_probe_map[pname]
            vp = eb_f.matrix_world @ eb_f.data.vertices[vi].co
            exp_v = Vector((gpos[0], -gpos[2], gpos[1]))
            max_vert_err_mm = max(max_vert_err_mm, float((vp - exp_v).length) * 1000.0)

    return {
        "glb_path": str(OUT_GLB.relative_to(ROOT)),
        "glb_size_bytes": total_len,
        "magic_ok": magic == 0x46546C67,
        "gltf_skin_joints": len(skin0["joints"]),
        "has_joints_1_overflow": has_j1,
        "body_morph_targets_count": len(body_targets),
        "animation_count": len(anims),
        "animation_channel_paths": anim_paths,
        "reimport_morph_keys": [kb.name for kb in imp_sk.key_blocks] if imp_sk else [],
        "reimport_9pose_max_bone_err_mm": round(max_bone_err_mm, 4),
        "reimport_9pose_max_probe_vert_err_mm": round(max_vert_err_mm, 4),
    }


def _run_20_pose_and_glb() -> dict[str, Any]:
    """Evaluate all 20 poses with PSD active + Pataka/Tripataka fixes and export tested GLB."""
    bpy.ops.wm.open_mainfile(filepath=str(IN_DANCER_BLEND))
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]
    body = bpy.data.objects["HumanBody_Production"]
    submeshes = [bpy.data.objects[n] for n in ("Eye_L", "Eye_R", "UpperTeeth", "LowerTeeth", "Tongue") if n in bpy.data.objects]

    bm_rest = bmesh.new()
    bm_rest.from_mesh(body.data)
    bm_rest.verts.ensure_lookup_table()
    bm_rest.edges.ensure_lookup_table()
    bm_rest.faces.ensure_lookup_table()
    rest_coords = np.array([[v.co.x, v.co.y, v.co.z] for v in bm_rest.verts], dtype=np.float64)
    rest_edge_idx = np.array([[e.verts[0].index, e.verts[1].index] for e in bm_rest.edges], dtype=np.int64)
    rest_edge_lens = np.array([e.calc_length() for e in bm_rest.edges], dtype=np.float64)
    edge_regions = [_classify_rest_region(0.5 * (e.verts[0].co + e.verts[1].co)) for e in bm_rest.edges]
    rest_face_areas = np.array([f.calc_area() for f in bm_rest.faces], dtype=np.float64)
    face_regions = [_classify_rest_region(f.calc_center_median()) for f in bm_rest.faces]
    face_vsets = [set(v.index for v in f.verts) for f in bm_rest.faces]
    face_is_L = [f.calc_center_median().x >= 0.35 for f in bm_rest.faces]
    face_is_R = [f.calc_center_median().x <= -0.35 for f in bm_rest.faces]

    kd = KDTree(len(rest_coords))
    for i, c in enumerate(rest_coords):
        kd.insert(Vector(c), i)
    kd.balance()
    sym_pairs: list[tuple[int, int]] = []
    vis = np.zeros(len(rest_coords), dtype=bool)
    for i in np.argsort(-np.abs(rest_coords[:, 0])):
        i = int(i)
        if vis[i]:
            continue
        if abs(rest_coords[i, 0]) <= 1e-4:
            sym_pairs.append((i, i))
            vis[i] = True
            continue
        cands = [idx for (_, idx, _) in kd.find_range(Vector((-rest_coords[i, 0], rest_coords[i, 1], rest_coords[i, 2])), 0.002) if idx != i and not vis[idx]]
        j = int(cands[0]) if cands else i
        sym_pairs.append((i, j))
        vis[i] = True
        vis[j] = True
    probe_vert_indices = {k: int(kd.find(Vector(v))[1]) for k, v in PARITY_PROBE_SPEC.items()}
    bm_rest.free()

    hand_axes = _compute_hand_rest_axes(ctrl)
    pose_specs = build_pose_specs(ctrl, exp, hand_axes)
    pose_records = []
    for pid, label, fn, is_sym, _ in pose_specs:
        _reset_rig(ctrl)
        psd_vals = _apply_phase3c1_pose_override(pid, fn, ctrl, exp, body)
        metrics = _measure_deformed_pose(
            body, submeshes, rest_edge_idx, rest_edge_lens, edge_regions, rest_face_areas, face_regions, face_vsets, sym_pairs,
        )
        ov_cls = _classify_bvh_overlaps(body, face_vsets, face_regions, face_is_L, face_is_R)
        metrics["overlap_classification"] = ov_cls
        metrics["psd_weights"] = {k: round(float(v), 4) for k, v in psd_vals.items()}
        pose_records.append({"pose_id": pid, "label": label, "expected_symmetric": is_sym, "metrics": metrics})

    glb_val = _export_glb_and_verify_roundtrip(ctrl, exp, body, submeshes, hand_axes, probe_vert_indices)

    base20 = {r["pose_id"]: r["metrics"] for r in json.loads(BASE_20POSE_JSON.read_text(encoding="utf-8"))["poses"]}
    before_after_key = {}
    for pid in ("U01_neutral_apose", "U02_arm_elev_90", "U03_arm_elev_120", "U04_arm_elev_140", "U09_pataka_arm", "U10_tripataka_arm", "L03_deep_araimandi"):
        cur = next(r["metrics"] for r in pose_records if r["pose_id"] == pid)
        pre = base20.get(pid, {})
        before_after_key[pid] = {
            "before_max_stretch": pre.get("edge_stretch", {}).get("max"),
            "after_max_stretch": cur["edge_stretch"]["max"],
            "before_p99_stretch": pre.get("edge_stretch", {}).get("p99"),
            "after_p99_stretch": cur["edge_stretch"]["p99"],
            "before_overlaps_ge_0_30": pre.get("self_intersection_penetrations_ge_0_30mm"),
            "after_overlaps_ge_0_30": cur["self_intersection_penetrations_ge_0_30mm"],
            "after_hand_visible_ge_1_50": cur["overlap_classification"]["hand_visible_or_severe_ge_1_50mm"],
            "after_symmetry_mm": cur["deformed_symmetry_max_mm"],
        }

    out = {
        "schema_version": "1.0",
        "phase": "Phase 3C.1 20-Pose & GLB Export Validation",
        "before_after_key_poses": before_after_key,
        "glb_validation": glb_val,
        "poses": pose_records,
    }
    OUT_20POSE_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _setup_open_p3c1_scene_ctx(rx: int, ry: int) -> dict[str, Any]:
    """Configure EEVEE, neutral material, IK/FK defaults & precomputed mesh topology on ALREADY-OPEN scene."""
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

    cam_obj = bpy.data.objects.get("Regression_Cam")
    if cam_obj is None:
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
    face_is_L = [f.calc_center_median().x >= 0.35 for f in bm_rest.faces]
    face_is_R = [f.calc_center_median().x <= -0.35 for f in bm_rest.faces]

    foot_L_mask = (rest_v[:, 0] > 0.04) & (rest_v[:, 2] <= 0.085)
    foot_R_mask = (rest_v[:, 0] < -0.04) & (rest_v[:, 2] <= 0.085)
    bm_rest.free()

    return {
        "ctrl": ctrl,
        "exp": exp,
        "body": body,
        "cam": cam_obj,
        "rest_v": rest_v,
        "edge_idx": edge_idx,
        "rest_edge_lens": rest_edge_lens,
        "edge_regs": edge_regs,
        "face_regs": face_regs,
        "face_vsets": face_vsets,
        "face_is_L": face_is_L,
        "face_is_R": face_is_R,
        "foot_L_mask": foot_L_mask,
        "foot_R_mask": foot_R_mask,
    }


def _sample_p42_kinematics(clip_path: Path) -> list[dict[str, Any]]:
    """Sample source DEF positions, knees, root, and wrist quaternions directly from untouched Phase 4.2 scene."""
    bpy.ops.wm.open_mainfile(filepath=str(clip_path))
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    f0 = int(bpy.context.scene.frame_start)
    f1 = int(bpy.context.scene.frame_end)
    ref_bones = ("DEF-spine", "DEF-foot.L", "DEF-foot.R", "DEF-toe.L", "DEF-toe.R", "DEF-shin.L", "DEF-shin.R", "DEF-hand.L", "DEF-hand.R")
    out = []
    for fr in range(f0, f1 + 1):
        bpy.context.scene.frame_set(fr)
        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        out.append({
            "frame": fr,
            "src_def": {dn: tuple(float(x) for x in rig.pose.bones[dn].matrix.translation) for dn in ref_bones},
            "knee_L_deg": _knee_flexion_deg(rig, "L"),
            "knee_R_deg": _knee_flexion_deg(rig, "R"),
            "wrist_L_q": tuple(float(x) for x in rig.pose.bones["DEF-hand.L"].matrix.to_quaternion()),
            "wrist_R_q": tuple(float(x) for x in rig.pose.bones["DEF-hand.R"].matrix.to_quaternion()),
            "spine_pos": tuple(float(x) for x in rig.pose.bones["DEF-spine"].matrix.translation),
        })
    return out


def _run_600_frame_regression(do_render: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate all 600 frames across `phase3c1_retarget_01..04.blend`."""
    all_rows: list[dict[str, Any]] = []
    clip_blocks: list[dict[str, Any]] = []

    for clip_id, out_mp4_name, p42_blend, p3c1_blend in REFINED_CLIPS:
        p42_kin = _sample_p42_kinematics(p42_blend)

        bpy.ops.wm.open_mainfile(filepath=str(p3c1_blend))
        sem42 = json.loads(bpy.context.scene.get("phase3c1_contact_states_json", "{}"))
        n_frames = len(p42_kin)

        ctx = _setup_open_p3c1_scene_ctx(640, 720)
        ctrl = ctx["ctrl"]
        exp = ctx["exp"]
        body = ctx["body"]
        face_vsets = ctx["face_vsets"]
        face_zones = ctx["face_regs"]
        face_is_L = ctx["face_is_L"]
        face_is_R = ctx["face_is_R"]

        clip_img_dir = CLIP_RENDERS_DIR / clip_id
        if do_render:
            clip_img_dir.mkdir(parents=True, exist_ok=True)
            cam_smooth_x = 0.0

        clip_rows: list[dict[str, Any]] = []
        p42_knee_L, p42_knee_R = [], []
        p3c1_knee_L, p3c1_knee_R = [], []
        wrist_angle_diffs_deg = []
        root_xy_devs_mm = []
        anchored_skate_events = 0
        transition_skate_events = 0
        prev_state: dict[str, Any] | None = None
        prev_ball_xy: dict[str, Vector] | None = None

        for f_idx in range(n_frames):
            bpy.context.scene.frame_set(f_idx)
            bpy.context.view_layer.update()

            src_k = p42_kin[f_idx]
            row, cur_state = _evaluate_frame_metrics(ctx, src_k["src_def"], prev_state)
            ov_cls = _classify_bvh_overlaps(body, face_vsets, face_zones, face_is_L, face_is_R)
            row["overlap_classification"] = ov_cls

            ball_L = exp.pose.bones["DEF-toe.L"].matrix.translation.copy()
            ball_R = exp.pose.bones["DEF-toe.R"].matrix.translation.copy()
            sem_L = sem42.get("L", ["FULL_PLANTED"] * n_frames)[f_idx]
            sem_R = sem42.get("R", ["FULL_PLANTED"] * n_frames)[f_idx]
            anch_skate_mm = 0.0
            trans_skate_mm = 0.0
            if f_idx > 0 and prev_ball_xy is not None:
                sem_pL = sem42.get("L", ["FULL_PLANTED"] * n_frames)[f_idx - 1]
                sem_pR = sem42.get("R", ["FULL_PLANTED"] * n_frames)[f_idx - 1]
                for side, cur_b, prev_b, s_c, s_p, z_c in (
                    ("L", ball_L, prev_ball_xy["L"], sem_L, sem_pL, row["foot_L_z_m"]),
                    ("R", ball_R, prev_ball_xy["R"], sem_R, sem_pR, row["foot_R_z_m"]),
                ):
                    d_b = math.hypot(cur_b.x - prev_b.x, cur_b.y - prev_b.y) * 1000.0
                    is_anch = (s_c in ANCHORED_STATES and s_p in ANCHORED_STATES)
                    if is_anch and z_c <= 0.025:
                        anch_skate_mm = max(anch_skate_mm, d_b)
                        if d_b > 8.0:
                            anchored_skate_events += 1
                    elif z_c <= 0.025 and float(row[f"skate_{side}_mm"]) > 8.0:
                        trans_skate_mm = max(trans_skate_mm, float(row[f"skate_{side}_mm"]))
                        transition_skate_events += 1
            prev_ball_xy = {"L": ball_L.copy(), "R": ball_R.copy()}

            row["clip_id"] = clip_id
            row["frame"] = f_idx
            row["skate_max_mm"] = round(max(float(row["skate_L_mm"]), float(row["skate_R_mm"])), 3)
            row["anchored_skate_mm"] = round(anch_skate_mm, 3)
            row["transition_skate_mm"] = round(trans_skate_mm, 3)
            row["worst_stretch_region"] = max(
                row["regional_edge_stretch"].items(),
                key=lambda kv: kv[1]["max"],
            )[0]

            p3c1_knee_L.append(row["knee_L_deg"])
            p3c1_knee_R.append(row["knee_R_deg"])
            p42_knee_L.append(src_k["knee_L_deg"])
            p42_knee_R.append(src_k["knee_R_deg"])

            sp_cur = exp.pose.bones["DEF-spine"].matrix.translation
            sp_ref = Vector(src_k["spine_pos"])
            root_xy_devs_mm.append(math.hypot(sp_cur.x - sp_ref.x, sp_cur.y - sp_ref.y) * 1000.0)

            qL_c = exp.pose.bones["DEF-hand.L"].matrix.to_quaternion()
            qL_r = Quaternion(src_k["wrist_L_q"])
            qR_c = exp.pose.bones["DEF-hand.R"].matrix.to_quaternion()
            qR_r = Quaternion(src_k["wrist_R_q"])
            w_err = max(math.degrees(qL_c.rotation_difference(qL_r).angle), math.degrees(qR_c.rotation_difference(qR_r).angle))
            wrist_angle_diffs_deg.append(w_err)

            vis_sev = ov_cls["severity_buckets"]["visible_1_50_to_4_00mm"] + 2.0 * ov_cls["severity_buckets"]["severe_ge_4_00mm"]
            score = (
                2.5 * max(0.0, row["edge_stretch"]["max"] - 2.4)
                + 0.015 * vis_sev
                + 0.05 * max(row["anchored_skate_mm"], row["transition_skate_mm"])
                + 1.5 * row["floor_pen_mm"]
            )
            row["defect_score"] = round(float(score), 4)

            if do_render:
                pel_x = float(sp_cur.x)
                cam_smooth_x = pel_x if f_idx == 0 else (0.78 * cam_smooth_x + 0.22 * pel_x)
                ctx["cam"].location = Vector((cam_smooth_x, -3.15, 0.96))
                ctx["cam"].rotation_euler = (Vector((cam_smooth_x, 0.0, 0.88)) - ctx["cam"].location).to_track_quat("-Z", "Y").to_euler()
                bpy.context.scene.render.filepath = str(clip_img_dir / f"f_{f_idx:03d}.png")
                bpy.ops.render.render(write_still=True)

            prev_state = cur_state
            clip_rows.append(row)
            all_rows.append(row)

        if do_render:
            _encode_mp4(clip_img_dir, PHASE3C1_DIR / out_mp4_name)

        corr_L = float(np.corrcoef(p3c1_knee_L, p42_knee_L)[0, 1]) if np.std(p3c1_knee_L) > 1e-4 else 1.0
        corr_R = float(np.corrcoef(p3c1_knee_R, p42_knee_R)[0, 1]) if np.std(p3c1_knee_R) > 1e-4 else 1.0
        summary = _summarize_percentiles(clip_rows)
        summary["anchored_skate_events_gt_8mm"] = anchored_skate_events
        summary["transition_skate_events_gt_8mm"] = transition_skate_events
        summary["max_anchored_skate_mm"] = round(max(r["anchored_skate_mm"] for r in clip_rows), 3)
        summary["max_transition_skate_mm"] = round(max(r["transition_skate_mm"] for r in clip_rows), 3)
        summary["knee_flexion_corr_vs_phase42_L"] = round(corr_L, 5)
        summary["knee_flexion_corr_vs_phase42_R"] = round(corr_R, 5)
        summary["root_xy_deviation_mean_mm"] = round(float(np.mean(root_xy_devs_mm)), 3)
        summary["root_xy_deviation_max_mm"] = round(float(np.max(root_xy_devs_mm)), 3)
        summary["wrist_orientation_delta_mean_deg"] = round(float(np.mean(wrist_angle_diffs_deg)), 3)
        summary["wrist_orientation_delta_max_deg"] = round(float(np.max(wrist_angle_diffs_deg)), 3)
        summary["visible_plus_severe_overlaps_p95"] = round(float(np.percentile(
            [r["overlap_classification"]["severity_buckets"]["visible_1_50_to_4_00mm"] + r["overlap_classification"]["severity_buckets"]["severe_ge_4_00mm"] for r in clip_rows], 95
        )), 2)
        clip_blocks.append({"clip_id": clip_id, "summary": summary, "frames": clip_rows})

    # Rank Top-30 defect frames (open each clip at most once when rendering)
    ranked = sorted(all_rows, key=lambda r: -r["defect_score"])
    top30 = []
    if do_render:
        WORST30_DIR.mkdir(parents=True, exist_ok=True)
        by_clip_rk: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for rk, r in enumerate(ranked[:30], start=1):
            by_clip_rk.setdefault(r["clip_id"], []).append((rk, r))
        for cid_r, items in by_clip_rk.items():
            cpath = next(b for cid, _, _, b in REFINED_CLIPS if cid == cid_r)
            bpy.ops.wm.open_mainfile(filepath=str(cpath))
            exp = bpy.data.objects["Nritya_Export_Skeleton"]
            w_ctx = _setup_open_p3c1_scene_ctx(720, 720)
            for rk, r in items:
                img_path = WORST30_DIR / f"rank_{rk:02d}_{r['clip_id']}_f{r['frame']:03d}.png"
                bpy.context.scene.frame_set(int(r["frame"]))
                bpy.context.view_layer.update()
                px = float(exp.pose.bones["DEF-spine"].matrix.translation.x)
                cam = w_ctx["cam"]
                cam.location = Vector((px + 0.55, -2.55, 1.05))
                cam.rotation_euler = (Vector((px, 0.0, 0.88)) - cam.location).to_track_quat("-Z", "Y").to_euler()
                bpy.context.scene.render.filepath = str(img_path)
                bpy.ops.render.render(write_still=True)

    for rk, r in enumerate(ranked[:30], start=1):
        img_path = WORST30_DIR / f"rank_{rk:02d}_{r['clip_id']}_f{r['frame']:03d}.png"
        top30.append({
            "rank": rk,
            "clip_id": r["clip_id"],
            "frame": r["frame"],
            "defect_score": r["defect_score"],
            "max_stretch": r["edge_stretch"]["max"],
            "worst_stretch_region": r["worst_stretch_region"],
            "min_compression": r["edge_stretch"]["min"],
            "self_intersections_ge_0_30mm": r["self_intersection_pen_total"],
            "hand_intersections_ge_0_30mm": r["self_intersection_by_region"]["hand_fingers"],
            "visible_or_severe_overlaps": (
                r["overlap_classification"]["severity_buckets"]["visible_1_50_to_4_00mm"]
                + r["overlap_classification"]["severity_buckets"]["severe_ge_4_00mm"]
            ),
            "floor_pen_mm": r["floor_pen_mm"],
            "skate_max_mm": r["skate_max_mm"],
            "anchored_skate_mm": r["anchored_skate_mm"],
            "render_path": str(img_path.relative_to(ROOT)),
        })

    glob_summary = _summarize_percentiles(all_rows)
    glob_summary["total_anchored_skate_events_gt_8mm"] = sum(c["summary"]["anchored_skate_events_gt_8mm"] for c in clip_blocks)
    glob_summary["total_transition_skate_events_gt_8mm"] = sum(c["summary"]["transition_skate_events_gt_8mm"] for c in clip_blocks)
    glob_summary["max_anchored_skate_mm"] = round(max(r["anchored_skate_mm"] for r in all_rows), 3)
    glob_summary["max_transition_skate_mm"] = round(max(r["transition_skate_mm"] for r in all_rows), 3)
    glob_summary["overlap_severity_totals_p50_p95_max"] = {
        bk: {
            "p50": round(float(np.percentile([r["overlap_classification"]["severity_buckets"][bk] for r in all_rows], 50)), 2),
            "p95": round(float(np.percentile([r["overlap_classification"]["severity_buckets"][bk] for r in all_rows], 95)), 2),
            "max": int(max(r["overlap_classification"]["severity_buckets"][bk] for r in all_rows)),
        }
        for bk in ("grazing_lt_0_30mm", "minor_0_30_to_1_50mm", "visible_1_50_to_4_00mm", "severe_ge_4_00mm")
    }

    base_reg = json.loads(BASE_FULL_REG_JSON.read_text(encoding="utf-8"))["global_summary"]
    before_after_600 = {
        "max_stretch_p95": [base_reg["max_stretch"]["p95"], glob_summary["max_stretch"]["p95"]],
        "max_stretch_p99": [base_reg["max_stretch"]["p99"], glob_summary["max_stretch"]["p99"]],
        "max_stretch_max": [base_reg["max_stretch"]["max"], glob_summary["max_stretch"]["max"]],
        "shoulder_axilla_max_stretch": [base_reg["by_region_max_stretch"]["shoulder_axilla"]["max"], glob_summary["by_region_max_stretch"]["shoulder_axilla"]["max"]],
        "self_intersections_p50_max": [[base_reg["self_intersections"]["p50"], base_reg["self_intersections"]["max"]], [glob_summary["self_intersections"]["p50"], glob_summary["self_intersections"]["max"]]],
        "finger_intersections_p50_max": [[base_reg["finger_intersections"]["p50"], base_reg["finger_intersections"]["max"]], [glob_summary["finger_intersections"]["p50"], glob_summary["finger_intersections"]["max"]]],
        "floor_pen_max_mm": [base_reg["floor_pen_mm"]["max"], glob_summary["floor_pen_mm"]["max"]],
        "skate_p99_mm": [base_reg["skate_max_mm"]["p99"], glob_summary["skate_max_mm"]["p99"]],
        "skate_max_mm": [base_reg["skate_max_mm"]["max"], glob_summary["skate_max_mm"]["max"]],
    }

    reg_report = {
        "schema_version": "1.0",
        "phase": "Phase 3C.1 Full 600-Frame Motion Regression",
        "total_frames_evaluated": len(all_rows),
        "before_after_global": before_after_600,
        "global_summary": glob_summary,
        "clips": clip_blocks,
    }
    OUT_FULL_REG_JSON.write_text(json.dumps(reg_report, indent=2), encoding="utf-8")
    OUT_DEFECTS_JSON.write_text(json.dumps({"top_30": top30}, indent=2), encoding="utf-8")
    return reg_report, top30


def main() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    PHASE3C1_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-renders", action="store_true")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args(argv)
    do_render = bool(args.render and not args.skip_renders)

    res20 = _run_20_pose_and_glb()
    reg, top30 = _run_600_frame_regression(do_render=do_render)

    print("PHASE3C1_VALIDATE_SUMMARY:", json.dumps({
        "before_after_20pose_key": res20["before_after_key_poses"],
        "glb_validation": res20["glb_validation"],
        "before_after_600": reg["before_after_global"],
        "clip_skates_and_knee_corr": [
            {
                "clip": c["clip_id"],
                "anchored_gt8": c["summary"]["anchored_skate_events_gt_8mm"],
                "trans_gt8": c["summary"]["transition_skate_events_gt_8mm"],
                "skate_max_mm": c["summary"]["skate_max_mm"]["max"],
                "floor_pen_max_mm": c["summary"]["floor_pen_mm"]["max"],
                "knee_corr_L": c["summary"]["knee_flexion_corr_vs_phase42_L"],
                "knee_corr_R": c["summary"]["knee_flexion_corr_vs_phase42_R"],
            }
            for c in reg["clips"]
        ],
        "top3_defects": top30[:3],
    }, indent=2))


if __name__ == "__main__":
    main()
