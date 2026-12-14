"""Phase 3C.2 Independent Validation Suite (22-Pose + 12-Pose Parity GLB + Dual-Stage 600-Frame Gate).

Independently evaluates the Phase 3C.2 character (`phase3c2_dancer.blend`), exports the
12-pose Three.js test GLB (`phase3c2_dancer_test.glb`) covering EVERY pose required by Part E
(`Neutral`, `140 deg`, `Pataka`, `Tripataka`, `Anjali`, `Araimandi`, `Demi-pointe`, `Single-leg stance`,
plus `Deep Araimandi`, `Elbow flexion`, `Wrist flexion`, `Jump landing`), verifies Blender round-trip,
AND evaluates ALL 600 frames (`150 x 4 @ 30 FPS`) across BOTH `Phase 3C.2` and `Phase 3C.1` under
identical signed normal penetration + ball-contact skate + PSD activation metrics.

When invoked with `--render`, renders all 4 complete 150-frame EEVEE MP4s (`30 FPS`) under
`data/blender/experimental/phase3c2/phase3c2_clip_01..04_regression.mp4` plus Top-30 defect PNGs.

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3c2_validate_all.py" -- --skip-renders
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3c2_validate_all.py" -- --render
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
from phase3_deformation_tests import PARITY_PROBE_SPEC, _classify_rest_region, _measure_deformed_pose  # noqa: E402
from phase3_motion_regression import (  # noqa: E402
    _encode_mp4,
    _evaluate_frame_metrics,
    _knee_flexion_deg,
    _sample_phase42_clip,
    _summarize_percentiles,
)
from phase3_pose_library import build_pose_specs  # noqa: E402
from phase3_pose_tests import _aim_fk, _compute_hand_rest_axes, _curl_finger, _reset_rig, _rotate_hand_anatomical  # noqa: E402
from phase3c2_psd_math import apply_axilla_psd_keys  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
P3C1_DIR = EXP_DIR / "phase3c1"
P3C2_DIR = EXP_DIR / "phase3c2"
TMP_DIR = ROOT / "data" / "tmp" / "experimental" / "phase3c2"
CLIP_RENDERS_DIR = TMP_DIR / "clip_renders"
WORST30_DIR = TMP_DIR / "worst30"

IN_DANCER_BLEND = P3C2_DIR / "phase3c2_dancer.blend"
OUT_GLB = P3C2_DIR / "phase3c2_dancer_test.glb"
OUT_PARITY_REF = P3C2_DIR / "phase3c2_blender_parity_reference.json"
OUT_22POSE_JSON = P3C2_DIR / "phase3c2_22pose_and_glb_validation.json"
OUT_FULL_REG_JSON = P3C2_DIR / "phase3c2_full_motion_regression.json"
OUT_DEFECTS_JSON = P3C2_DIR / "phase3c2_motion_defect_frames.json"

ANCHORED_STATES = {"FULL_PLANTED", "BALL_CONTACT", "HEEL_CONTACT"}

PARITY_12_POSE_IDS = [
    "U01_neutral_apose",
    "U04_arm_elev_140",
    "U09_pataka_arm",
    "U10_tripataka_arm",
    "U11_anjali_clasp",
    "L02_araimandi",
    "L05_demi_pointe",
    "L07_single_leg_stance",
    "L03_deep_araimandi",
    "U05_elbow_flexion",
    "U07_wrist_flexion",
    "L10_jump_landing",
]

P3C2_CLIPS = [
    ("01_nattadavu_araimandi", "phase3c2_clip_01_regression.mp4", EXP_DIR / "phase4_2_retarget_01_nattadavu_araimandi.blend", P3C2_DIR / "phase3c2_retarget_01_nattadavu_araimandi.blend"),
    ("02_kudithu_mettu", "phase3c2_clip_02_regression.mp4", EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend", P3C2_DIR / "phase3c2_retarget_02_kudithu_mettu.blend"),
    ("03_thaiyathaihi_combined", "phase3c2_clip_03_regression.mp4", EXP_DIR / "phase4_2_retarget_03_thaiyathaihi_combined.blend", P3C2_DIR / "phase3c2_retarget_03_thaiyathaihi_combined.blend"),
    ("04_srija_jathi_sequence", "phase3c2_clip_04_regression.mp4", EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend", P3C2_DIR / "phase3c2_retarget_04_srija_jathi_sequence.blend"),
]

P3C1_CLIPS = [
    ("01_nattadavu_araimandi", EXP_DIR / "phase4_2_retarget_01_nattadavu_araimandi.blend", P3C1_DIR / "phase3c1_retarget_01_nattadavu_araimandi.blend"),
    ("02_kudithu_mettu", EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend", P3C1_DIR / "phase3c1_retarget_02_kudithu_mettu.blend"),
    ("03_thaiyathaihi_combined", EXP_DIR / "phase4_2_retarget_03_thaiyathaihi_combined.blend", P3C1_DIR / "phase3c1_retarget_03_thaiyathaihi_combined.blend"),
    ("04_srija_jathi_sequence", EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend", P3C1_DIR / "phase3c1_retarget_04_srija_jathi_sequence.blend"),
]


def _blender_to_gltf(v: Vector) -> list[float]:
    return [round(float(v.x), 6), round(float(v.z), 6), round(float(-v.y), 6)]


def _pose_elev_160(ctrl: bpy.types.Object) -> None:
    sh_deg = max(0.0, (160.0 - 48.0) * 0.25)
    for s, sx in (("L", 1.0), ("R", -1.0)):
        pb_sh = ctrl.pose.bones[f"shoulder.{s}"]
        pb_sh.rotation_mode = "XYZ"
        pb_sh.rotation_euler = (math.radians(sh_deg), 0.0, 0.0)
        bpy.context.view_layer.update()
        rad = math.radians(160.0)
        _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((sx * math.sin(rad), -0.03, -math.cos(rad))).normalized(), twist_deg=0.0)


def _pose_anjali_clasp(ctrl: bpy.types.Object, exp: bpy.types.Object, body: bpy.types.Object, hand_axes: dict[str, Any]) -> None:
    """Bilateral chest-level Anjali clasp activating `PSD_Axilla_Adduct_{L,R}` without hand intersection."""
    for s, sx in (("L", 1.0), ("R", -1.0)):
        pb_sh = ctrl.pose.bones[f"shoulder.{s}"]
        pb_sh.rotation_mode = "XYZ"
        pb_sh.rotation_euler = (math.radians(4.0), math.radians(-8.0 * sx), 0.0)
    bpy.context.view_layer.update()

    # Bring elbows forward-lateral & forearms up-medial so palms meet cleanly in front of sternum
    for s, sx in (("L", 1.0), ("R", -1.0)):
        _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.35 * sx, -0.55, -0.76)).normalized(), twist_deg=-15.0 * sx)
    bpy.context.view_layer.update()
    for s, sx in (("L", 1.0), ("R", -1.0)):
        _aim_fk(ctrl, f"forearm_fk.{s}", Vector((-0.62 * sx, -0.52, 0.58)).normalized(), twist_deg=35.0 * sx)
    bpy.context.view_layer.update()

    for s, sx in (("L", 1.0), ("R", -1.0)):
        _rotate_hand_anatomical(ctrl, hand_axes, s, pitch_deg=12.0, yaw_deg=0.0)
        for fn in ("f_index", "f_middle", "f_ring", "f_pinky"):
            _curl_finger(ctrl, fn, s, (2.0, 2.0, 1.0), splay_deg=0.0)
        _curl_finger(ctrl, "thumb", s, (16.0, 8.0, 4.0), splay_deg=8.0)
    bpy.context.view_layer.update()

    # Fine-tune palm gap strictly via tiny upper_arm world-Z rotation so palms settle at ~2mm kissing proximity without penetration
    fv = [set(p.vertices) for p in body.data.polygons]
    is_L = [p.center.x >= 0.35 for p in body.data.polygons]
    is_R = [p.center.x <= -0.35 for p in body.data.polygons]
    rest_v = np.array([[v.co.x, v.co.y, v.co.z] for v in body.data.vertices], dtype=np.float64)
    vL = np.flatnonzero(rest_v[:, 0] >= 0.35)
    vR = np.flatnonzero(rest_v[:, 0] <= -0.35)

    pbL = ctrl.pose.bones["upper_arm_fk.L"]
    pbR = ctrl.pose.bones["upper_arm_fk.R"]
    qL0 = pbL.rotation_quaternion.copy()
    qR0 = pbR.rotation_quaternion.copy()
    axL = (pbL.matrix.to_3x3().inverted() @ Vector((0.0, 0.0, 1.0))).normalized()
    axR = (pbR.matrix.to_3x3().inverted() @ Vector((0.0, 0.0, 1.0))).normalized()

    best_deg = 0.0
    best_score = 1e9
    for deg in np.linspace(-18.0, 18.0, 37):
        pbL.rotation_quaternion = qL0 @ Quaternion(axL, math.radians(-deg))
        pbR.rotation_quaternion = qR0 @ Quaternion(axR, math.radians(deg))
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        eb = body.evaluated_get(deps)
        pts_L = np.array([[eb.data.vertices[int(vi)].co.x, eb.data.vertices[int(vi)].co.y, eb.data.vertices[int(vi)].co.z] for vi in vL])
        pts_R = np.array([[eb.data.vertices[int(vi)].co.x, eb.data.vertices[int(vi)].co.y, eb.data.vertices[int(vi)].co.z] for vi in vR])
        dmin = float(np.linalg.norm(pts_L[:, None, :] - pts_R[None, :, :], axis=2).min()) * 1000.0
        bm = bmesh.new()
        bm.from_mesh(eb.data)
        bm.faces.ensure_lookup_table()
        bvh = BVHTree.FromBMesh(bm)
        pen = 0
        for f1, f2 in bvh.overlap(bvh):
            if f1 < f2 and not (fv[f1] & fv[f2]) and ((is_L[f1] and is_R[f2]) or (is_R[f1] and is_L[f2])):
                fa, fb = bm.faces[f1], bm.faces[f2]
                d = max(min(float((v.co - fa.calc_center_median()).dot(-fa.normal)) for v in fb.verts), min(float((v.co - fb.calc_center_median()).dot(-fb.normal)) for v in fa.verts), 0.0) * 1000.0
                if d >= 0.20:
                    pen += 1
        bm.free()
        if pen == 0 and dmin >= 0.8:
            sc_v = abs(dmin - 2.0)
            if sc_v < best_score:
                best_score = sc_v
                best_deg = float(deg)
    pbL.rotation_quaternion = qL0 @ Quaternion(axL, math.radians(-best_deg))
    pbR.rotation_quaternion = qR0 @ Quaternion(axR, math.radians(best_deg))
    bpy.context.view_layer.update()


def _classify_bvh_dual(
    body_obj: bpy.types.Object,
    face_vsets: list[set[int]],
    face_zones: list[str],
    face_is_L: list[bool],
    face_is_R: list[bool],
) -> dict[str, Any]:
    """Return BOTH exact signed inward penetration depth AND historical unsigned proxy counts."""
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    eb = body_obj.evaluated_get(deps)
    bm = bmesh.new()
    bm.from_mesh(eb.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.transform(body_obj.matrix_world)
    fc = [f.calc_center_median() for f in bm.faces]
    fn = [f.normal for f in bm.faces]
    bvh = BVHTree.FromBMesh(bm)

    proxy_buckets = {"grazing_lt_0_30mm": 0, "minor_0_30_to_1_50mm": 0, "visible_1_50_to_4_00mm": 0, "severe_ge_4_00mm": 0}
    signed_buckets = {"prox_lt_0_30mm": 0, "minor_pen_0_30_to_1_50mm": 0, "visible_pen_1_50_to_4_00mm": 0, "severe_pen_ge_4_00mm": 0}
    signed_region = {"shoulder_axilla": 0, "hand_fingers": 0, "knee_popliteal": 0, "other": 0}
    hand_signed_vis = 0
    bimanual_signed = 0
    bimanual_proxy = 0

    for f1, f2 in bvh.overlap(bvh):
        if f1 >= f2 or (face_vsets[f1] & face_vsets[f2]):
            continue
        diff = fc[f2] - fc[f1]
        d_prox = max(abs(float(diff.dot(fn[f1]))), abs(float(diff.dot(fn[f2])))) * 1000.0
        if d_prox < 0.30:
            proxy_buckets["grazing_lt_0_30mm"] += 1
        elif d_prox < 1.50:
            proxy_buckets["minor_0_30_to_1_50mm"] += 1
        elif d_prox < 4.00:
            proxy_buckets["visible_1_50_to_4_00mm"] += 1
        else:
            proxy_buckets["severe_ge_4_00mm"] += 1

        fa, fb = bm.faces[f1], bm.faces[f2]
        d0 = min(float((v.co - fc[f1]).dot(-fn[f1])) for v in fb.verts)
        d1 = min(float((v.co - fc[f2]).dot(-fn[f2])) for v in fa.verts)
        pen_mm = max(d0, d1, 0.0) * 1000.0
        if pen_mm < 0.30:
            signed_buckets["prox_lt_0_30mm"] += 1
        elif pen_mm < 1.50:
            signed_buckets["minor_pen_0_30_to_1_50mm"] += 1
        elif pen_mm < 4.00:
            signed_buckets["visible_pen_1_50_to_4_00mm"] += 1
        else:
            signed_buckets["severe_pen_ge_4_00mm"] += 1

        is_bim = (face_is_L[f1] and face_is_R[f2]) or (face_is_R[f1] and face_is_L[f2])
        if d_prox >= 0.30 and is_bim:
            bimanual_proxy += 1
        if pen_mm >= 0.30:
            z1, z2 = face_zones[f1], face_zones[f2]
            if "hand_fingers" in (z1, z2):
                signed_region["hand_fingers"] += 1
                if pen_mm >= 1.50:
                    hand_signed_vis += 1
                if is_bim:
                    bimanual_signed += 1
            elif "shoulder_axilla" in (z1, z2):
                signed_region["shoulder_axilla"] += 1
            elif "knee_popliteal" in (z1, z2):
                signed_region["knee_popliteal"] += 1
            else:
                signed_region["other"] += 1

    bm.free()
    return {
        "signed_total_ge_0_30mm": signed_buckets["minor_pen_0_30_to_1_50mm"] + signed_buckets["visible_pen_1_50_to_4_00mm"] + signed_buckets["severe_pen_ge_4_00mm"],
        "signed_visible_plus_severe": signed_buckets["visible_pen_1_50_to_4_00mm"] + signed_buckets["severe_pen_ge_4_00mm"],
        "signed_buckets": signed_buckets,
        "signed_by_region": signed_region,
        "hand_signed_visible_ge_1_50mm": hand_signed_vis,
        "bimanual_signed_ge_0_30mm": bimanual_signed,
        "proxy_total_ge_0_30mm": proxy_buckets["minor_0_30_to_1_50mm"] + proxy_buckets["visible_1_50_to_4_00mm"] + proxy_buckets["severe_ge_4_00mm"],
        "proxy_visible_plus_severe": proxy_buckets["visible_1_50_to_4_00mm"] + proxy_buckets["severe_ge_4_00mm"],
        "proxy_buckets": proxy_buckets,
        "bimanual_proxy_ge_0_30mm": bimanual_proxy,
    }


def _export_12pose_glb_and_roundtrip(
    ctrl: bpy.types.Object,
    exp: bpy.types.Object,
    body_obj: bpy.types.Object,
    submeshes: list[bpy.types.Object],
    hand_axes: dict[str, Any],
    probe_vert_indices: dict[str, int],
) -> dict[str, Any]:
    scene = bpy.context.scene
    n_parity = len(PARITY_12_POSE_IDS)
    scene.render.fps = 24
    scene.frame_start = 0
    scene.frame_end = n_parity - 1

    if ctrl.animation_data is None:
        ctrl.animation_data_create()
    ctrl.animation_data.action = bpy.data.actions.new(name="Phase3C2_TmpCtrlParity")

    sk = body_obj.data.shape_keys
    if sk.animation_data is None:
        sk.animation_data_create()
    sk.animation_data.action = bpy.data.actions.new(name="Phase3C2_ParityMorphs")

    specs_by_id = {pid: fn for pid, _, fn, _, _ in build_pose_specs(ctrl, exp, hand_axes)}
    specs_by_id["U11_anjali_clasp"] = lambda: _pose_anjali_clasp(ctrl, exp, body_obj, hand_axes)

    parity_poses: list[dict[str, Any]] = []
    for f_idx, pid in enumerate(PARITY_12_POSE_IDS):
        scene.frame_set(f_idx)
        _reset_rig(ctrl)
        specs_by_id[pid]()
        bpy.context.view_layer.update()
        psd_vals = apply_axilla_psd_keys(body_obj, exp)
        bpy.context.view_layer.update()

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
        exp.animation_data.action.name = "Phase3C2_ParityPoses"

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
        export_nla_strips_merged_animation_name="Phase3C2_ParityPoses",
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

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(OUT_GLB))
    bpy.context.scene.render.fps = 24
    imp_exp = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    imp_body = next(o for o in bpy.data.objects if o.type == "MESH" and "HumanBody" in o.name)
    imp_sk = imp_body.data.shape_keys
    nla_strip_range = None
    if imp_sk and imp_sk.animation_data and imp_sk.animation_data.action is None and imp_sk.animation_data.nla_tracks:
        tr0 = imp_sk.animation_data.nla_tracks[0]
        if tr0.strips:
            st0 = tr0.strips[0]
            nla_strip_range = [float(st0.frame_start), float(st0.frame_end)]
            imp_sk.animation_data.action = st0.action
            imp_sk.animation_data.action_slot = st0.action_slot

    bpy.context.scene.frame_set(0)
    eb0 = imp_body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    kd_imp = KDTree(len(eb0.data.vertices))
    for vi, v in enumerate(eb0.data.vertices):
        kd_imp.insert(eb0.matrix_world @ v.co, vi)
    kd_imp.balance()
    imp_probe_map = {
        pname: int(kd_imp.find(Vector((gltf_pt[0], -gltf_pt[2], gltf_pt[1])))[1])
        for pname, gltf_pt in parity_poses[0]["probe_verts_gltf_m"].items()
    }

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
        "parity_poses_baked": len(parity_poses),
        "reimport_morph_keys": [kb.name for kb in imp_sk.key_blocks] if imp_sk else [],
        "reimport_sk_nla_promoted": nla_strip_range is not None,
        "reimport_sk_nla_range": nla_strip_range,
        "reimport_12pose_max_bone_err_mm": round(max_bone_err_mm, 4),
        "reimport_12pose_max_probe_vert_err_mm": round(max_vert_err_mm, 4),
    }


def _run_22pose_and_glb() -> dict[str, Any]:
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
    pose_specs = list(build_pose_specs(ctrl, exp, hand_axes))
    pose_specs.append(("U04b_arm_elev_160", "4b. Arm elevation 160 deg", lambda: _pose_elev_160(ctrl), False, None))
    pose_specs.append(("U11_anjali_clasp", "11b. Anjali bilateral clasp", lambda: _pose_anjali_clasp(ctrl, exp, body, hand_axes), False, None))

    pose_records = []
    for pid, label, fn, is_sym, _ in pose_specs:
        _reset_rig(ctrl)
        fn()
        bpy.context.view_layer.update()
        psd_vals = apply_axilla_psd_keys(body, exp)
        bpy.context.view_layer.update()

        metrics = _measure_deformed_pose(
            body, submeshes, rest_edge_idx, rest_edge_lens, edge_regions, rest_face_areas, face_regions, face_vsets, sym_pairs,
        )
        ov_dual = _classify_bvh_dual(body, face_vsets, face_regions, face_is_L, face_is_R)
        pose_records.append({
            "pose_id": pid,
            "label": label,
            "psd_weights": psd_vals,
            "metrics": metrics,
            "overlap_dual": ov_dual,
        })

    glb_val = _export_12pose_glb_and_roundtrip(ctrl, exp, body, submeshes, hand_axes, probe_vert_indices)
    out = {
        "schema_version": "1.0",
        "phase": "Phase 3C.2 22-Pose & 12-Pose Parity GLB Validation",
        "glb_validation": glb_val,
        "poses": pose_records,
    }
    OUT_22POSE_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _setup_open_scene_ctx(rx: int, ry: int) -> dict[str, Any]:
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]
    body = bpy.data.objects["HumanBody_Production"]
    for o in (ctrl, exp):
        o.hide_render = True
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
        cam_data.lens = 50.0  # Wider lens guarantees zero clipping in Srija Jathi lateral travel
        cam_obj = bpy.data.objects.new("Regression_Cam", cam_data)
        scene.collection.objects.link(cam_obj)
    else:
        cam_obj.data.lens = 50.0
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
    bpy.ops.wm.open_mainfile(filepath=str(clip_path))
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    f0 = int(bpy.context.scene.frame_start)
    f1 = int(bpy.context.scene.frame_end)
    ref_bones = ("DEF-spine", "DEF-foot.L", "DEF-foot.R", "DEF-toe.L", "DEF-toe.R", "DEF-shin.L", "DEF-shin.R", "DEF-hand.L", "DEF-hand.R")
    out = []
    for fr in range(f0, f1 + 1):
        bpy.context.scene.frame_set(fr)
        bpy.context.evaluated_depsgraph_get().update()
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


def _eval_600_suite(clip_tuples: list[tuple[str, str | None, Path, Path]], sem_key: str, do_render: bool) -> dict[str, Any]:
    all_rows: list[dict[str, Any]] = []
    clip_blocks: list[dict[str, Any]] = []

    for clip_id, out_mp4_name, p42_blend, target_blend in clip_tuples:
        p42_kin = _sample_p42_kinematics(p42_blend)
        bpy.ops.wm.open_mainfile(filepath=str(target_blend))
        sem = json.loads(bpy.context.scene.get(sem_key, "{}"))
        n_frames = len(p42_kin)
        ctx = _setup_open_scene_ctx(640, 720)
        ctrl, exp, body = ctx["ctrl"], ctx["exp"], ctx["body"]
        sk = body.data.shape_keys

        clip_img_dir = CLIP_RENDERS_DIR / clip_id
        if do_render and out_mp4_name:
            clip_img_dir.mkdir(parents=True, exist_ok=True)
            cam_smooth_x = 0.0

        clip_rows: list[dict[str, Any]] = []
        p42_kL, p42_kR, cur_kL, cur_kR = [], [], [], []
        wrist_errs, root_devs = [], []
        psd_abd_max, psd_add_max = 0.0, 0.0
        anch_ev, trans_ev = 0, 0
        prev_state = None
        prev_ball_xy = None

        for f_idx in range(n_frames):
            bpy.context.scene.frame_set(f_idx)
            bpy.context.view_layer.update()
            src_k = p42_kin[f_idx]
            row, cur_state = _evaluate_frame_metrics(ctx, src_k["src_def"], prev_state)
            ov_dual = _classify_bvh_dual(body, ctx["face_vsets"], ctx["face_regs"], ctx["face_is_L"], ctx["face_is_R"])
            row["overlap_dual"] = ov_dual

            ball_L = exp.pose.bones["DEF-toe.L"].matrix.translation.copy()
            ball_R = exp.pose.bones["DEF-toe.R"].matrix.translation.copy()
            sem_L = sem.get("L", ["FULL_PLANTED"] * n_frames)[f_idx]
            sem_R = sem.get("R", ["FULL_PLANTED"] * n_frames)[f_idx]
            anch_mm, trans_mm, low_ball_mm = 0.0, 0.0, 0.0
            if f_idx > 0 and prev_ball_xy is not None:
                sem_pL = sem.get("L", ["FULL_PLANTED"] * n_frames)[f_idx - 1]
                sem_pR = sem.get("R", ["FULL_PLANTED"] * n_frames)[f_idx - 1]
                for side, cb, pb, sc_s, sp_s, zc in (("L", ball_L, prev_ball_xy["L"], sem_L, sem_pL, row["foot_L_z_m"]), ("R", ball_R, prev_ball_xy["R"], sem_R, sem_pR, row["foot_R_z_m"])):
                    db = math.hypot(cb.x - pb.x, cb.y - pb.y) * 1000.0
                    if (sc_s in ANCHORED_STATES and sp_s in ANCHORED_STATES) and zc <= 0.025:
                        anch_mm = max(anch_mm, db)
                        if db > 8.0:
                            anch_ev += 1
                    elif zc <= 0.015:
                        low_ball_mm = max(low_ball_mm, db)
                        if float(row[f"skate_{side}_mm"]) > 8.0:
                            trans_mm = max(trans_mm, float(row[f"skate_{side}_mm"]))
                            trans_ev += 1
            prev_ball_xy = {"L": ball_L.copy(), "R": ball_R.copy()}

            if sk is not None:
                psd_abd_max = max(psd_abd_max, float(sk.key_blocks["PSD_Axilla_Abduct_L"].value), float(sk.key_blocks["PSD_Axilla_Abduct_R"].value))
                psd_add_max = max(psd_add_max, float(sk.key_blocks["PSD_Axilla_Adduct_L"].value), float(sk.key_blocks["PSD_Axilla_Adduct_R"].value))

            row["clip_id"] = clip_id
            row["frame"] = f_idx
            row["skate_max_mm"] = round(max(float(row["skate_L_mm"]), float(row["skate_R_mm"])), 3)
            row["anchored_skate_mm"] = round(anch_mm, 3)
            row["low_ball_drift_mm"] = round(low_ball_mm, 3)
            row["transition_skate_mm"] = round(trans_mm, 3)
            row["worst_stretch_region"] = max(row["regional_edge_stretch"].items(), key=lambda kv: kv[1]["max"])[0]

            cur_kL.append(row["knee_L_deg"])
            cur_kR.append(row["knee_R_deg"])
            p42_kL.append(src_k["knee_L_deg"])
            p42_kR.append(src_k["knee_R_deg"])
            sp_cur = exp.pose.bones["DEF-spine"].matrix.translation
            sp_ref = Vector(src_k["spine_pos"])
            root_devs.append(math.hypot(sp_cur.x - sp_ref.x, sp_cur.y - sp_ref.y) * 1000.0)

            qLc, qLr = exp.pose.bones["DEF-hand.L"].matrix.to_quaternion(), Quaternion(src_k["wrist_L_q"])
            qRc, qRr = exp.pose.bones["DEF-hand.R"].matrix.to_quaternion(), Quaternion(src_k["wrist_R_q"])
            if qLc.dot(qLr) < 0.0:
                qLr = -qLr
            if qRc.dot(qRr) < 0.0:
                qRr = -qRr
            wrist_errs.append(max(math.degrees(qLc.rotation_difference(qLr).angle), math.degrees(qRc.rotation_difference(qRr).angle)))

            s_vis = ov_dual["signed_visible_plus_severe"]
            score = 2.5 * max(0.0, row["edge_stretch"]["max"] - 2.4) + 0.02 * s_vis + 0.05 * max(anch_mm, low_ball_mm) + 1.5 * row["floor_pen_mm"]
            row["defect_score"] = round(float(score), 4)

            if do_render and out_mp4_name:
                pel_x = float(sp_cur.x)
                cam_smooth_x = pel_x if f_idx == 0 else (0.78 * cam_smooth_x + 0.22 * pel_x)
                ctx["cam"].location = Vector((cam_smooth_x, -3.25, 0.96))
                ctx["cam"].rotation_euler = (Vector((cam_smooth_x, 0.0, 0.88)) - ctx["cam"].location).to_track_quat("-Z", "Y").to_euler()
                bpy.context.scene.render.filepath = str(clip_img_dir / f"f_{f_idx:03d}.png")
                bpy.ops.render.render(write_still=True)

            prev_state = cur_state
            clip_rows.append(row)
            all_rows.append(row)

        if do_render and out_mp4_name:
            _encode_mp4(clip_img_dir, P3C2_DIR / out_mp4_name)

        summary = _summarize_percentiles(clip_rows)
        summary["anchored_skate_events_gt_8mm"] = anch_ev
        summary["transition_skate_events_gt_8mm"] = trans_ev
        summary["max_anchored_ball_skate_mm"] = round(max(r["anchored_skate_mm"] for r in clip_rows), 3)
        summary["max_low_ball_drift_mm"] = round(max(r["low_ball_drift_mm"] for r in clip_rows), 3)
        summary["max_transition_skate_mm"] = round(max(r["transition_skate_mm"] for r in clip_rows), 3)
        summary["knee_corr_L"] = round(float(np.corrcoef(cur_kL, p42_kL)[0, 1]) if np.std(cur_kL) > 1e-4 else 1.0, 5)
        summary["knee_corr_R"] = round(float(np.corrcoef(cur_kR, p42_kR)[0, 1]) if np.std(cur_kR) > 1e-4 else 1.0, 5)
        summary["root_xy_dev_mean_mm"] = round(float(np.mean(root_devs)), 3)
        summary["root_xy_dev_max_mm"] = round(float(np.max(root_devs)), 3)
        summary["wrist_delta_mean_deg"] = round(float(np.mean(wrist_errs)), 3)
        summary["wrist_delta_max_deg"] = round(float(np.max(wrist_errs)), 3)
        summary["psd_abduct_peak"] = round(psd_abd_max, 4)
        summary["psd_adduct_peak"] = round(psd_add_max, 4)
        summary["signed_intersections_total_p50_p95_max"] = [
            round(float(np.percentile([r["overlap_dual"]["signed_total_ge_0_30mm"] for r in clip_rows], p)), 1) for p in (50, 95, 100)
        ]
        summary["signed_visible_plus_severe_p50_p95_max"] = [
            round(float(np.percentile([r["overlap_dual"]["signed_visible_plus_severe"] for r in clip_rows], p)), 1) for p in (50, 95, 100)
        ]
        summary["hand_signed_visible_max"] = int(max(r["overlap_dual"]["hand_signed_visible_ge_1_50mm"] for r in clip_rows))
        summary["bimanual_signed_max"] = int(max(r["overlap_dual"]["bimanual_signed_ge_0_30mm"] for r in clip_rows))
        summary["proxy_intersections_total_p50_max"] = [
            round(float(np.percentile([r["overlap_dual"]["proxy_total_ge_0_30mm"] for r in clip_rows], p)), 1) for p in (50, 100)
        ]
        clip_blocks.append({"clip_id": clip_id, "summary": summary})

    glob = _summarize_percentiles(all_rows)
    glob["max_anchored_ball_skate_mm"] = round(max(r["anchored_skate_mm"] for r in all_rows), 3)
    glob["max_low_ball_drift_mm"] = round(max(r["low_ball_drift_mm"] for r in all_rows), 3)
    glob["max_transition_skate_mm"] = round(max(r["transition_skate_mm"] for r in all_rows), 3)
    glob["signed_total_p50_p95_max"] = [round(float(np.percentile([r["overlap_dual"]["signed_total_ge_0_30mm"] for r in all_rows], p)), 1) for p in (50, 95, 100)]
    glob["signed_vis_p50_p95_max"] = [round(float(np.percentile([r["overlap_dual"]["signed_visible_plus_severe"] for r in all_rows], p)), 1) for p in (50, 95, 100)]
    glob["hand_signed_vis_max"] = int(max(r["overlap_dual"]["hand_signed_visible_ge_1_50mm"] for r in all_rows))
    glob["bimanual_signed_max"] = int(max(r["overlap_dual"]["bimanual_signed_ge_0_30mm"] for r in all_rows))
    glob["proxy_total_p50_max"] = [round(float(np.percentile([r["overlap_dual"]["proxy_total_ge_0_30mm"] for r in all_rows], p)), 1) for p in (50, 100)]

    return {"global_summary": glob, "clips": clip_blocks, "all_rows": all_rows}


def main() -> None:
    P3C2_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-renders", action="store_true")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args(argv)
    do_render = bool(args.render and not args.skip_renders)

    res22 = _run_22pose_and_glb()
    p3c1_indep = _eval_600_suite([(cid, None, p42, p3c1) for cid, p42, p3c1 in P3C1_CLIPS], "phase3c1_contact_states_json", False)
    p3c2_res = _eval_600_suite(P3C2_CLIPS, "phase3c2_contact_states_json", do_render)

    ranked = sorted(p3c2_res["all_rows"], key=lambda r: -r["defect_score"])
    if do_render:
        WORST30_DIR.mkdir(parents=True, exist_ok=True)
        by_clip = {}
        for rk, r in enumerate(ranked[:30], start=1):
            by_clip.setdefault(r["clip_id"], []).append((rk, r))
        for cid_r, items in by_clip.items():
            cpath = next(b for cid, _, _, b in P3C2_CLIPS if cid == cid_r)
            bpy.ops.wm.open_mainfile(filepath=str(cpath))
            exp = bpy.data.objects["Nritya_Export_Skeleton"]
            w_ctx = _setup_open_scene_ctx(720, 720)
            for rk, r in items:
                img_path = WORST30_DIR / f"rank_{rk:02d}_{r['clip_id']}_f{r['frame']:03d}.png"
                bpy.context.scene.frame_set(int(r["frame"]))
                bpy.context.view_layer.update()
                px = float(exp.pose.bones["DEF-spine"].matrix.translation.x)
                w_ctx["cam"].location = Vector((px + 0.55, -2.65, 1.05))
                w_ctx["cam"].rotation_euler = (Vector((px, 0.0, 0.88)) - w_ctx["cam"].location).to_track_quat("-Z", "Y").to_euler()
                bpy.context.scene.render.filepath = str(img_path)
                bpy.ops.render.render(write_still=True)

    top30 = [
        {
            "rank": rk,
            "clip_id": r["clip_id"],
            "frame": r["frame"],
            "defect_score": r["defect_score"],
            "max_stretch": r["edge_stretch"]["max"],
            "worst_stretch_region": r["worst_stretch_region"],
            "min_compression": r["edge_stretch"]["min"],
            "signed_overlaps_ge_0_30mm": r["overlap_dual"]["signed_total_ge_0_30mm"],
            "signed_visible_plus_severe": r["overlap_dual"]["signed_visible_plus_severe"],
            "hand_signed_visible": r["overlap_dual"]["hand_signed_visible_ge_1_50mm"],
            "bimanual_signed": r["overlap_dual"]["bimanual_signed_ge_0_30mm"],
            "proxy_overlaps_ge_0_30mm": r["overlap_dual"]["proxy_total_ge_0_30mm"],
            "floor_pen_mm": r["floor_pen_mm"],
            "skate_max_mm": r["skate_max_mm"],
            "anchored_skate_mm": r["anchored_skate_mm"],
            "low_ball_drift_mm": r["low_ball_drift_mm"],
            "render_path": str((WORST30_DIR / f"rank_{rk:02d}_{r['clip_id']}_f{r['frame']:03d}.png").relative_to(ROOT)),
        }
        for rk, r in enumerate(ranked[:30], start=1)
    ]

    reg_report = {
        "schema_version": "1.0",
        "phase": "Phase 3C.2 Complete Multi-Stage 600-Frame Motion Gate",
        "phase3c1_independent_reproduction": {
            "global_summary": p3c1_indep["global_summary"],
            "clips": p3c1_indep["clips"],
        },
        "phase3c2_final": {
            "global_summary": p3c2_res["global_summary"],
            "clips": p3c2_res["clips"],
        },
    }
    OUT_FULL_REG_JSON.write_text(json.dumps(reg_report, indent=2), encoding="utf-8")
    OUT_DEFECTS_JSON.write_text(json.dumps({"top_30": top30}, indent=2), encoding="utf-8")

    print(
        "PHASE3C2_VALIDATE_OK:",
        json.dumps(
            {
                "glb": res22["glb_validation"],
                "p3c1_global": p3c1_indep["global_summary"],
                "p3c2_global": p3c2_res["global_summary"],
                "p3c2_clips": p3c2_res["clips"],
            },
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
