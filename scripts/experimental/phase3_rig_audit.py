"""Stage A — Deep Rig Audit for Nritya Phase 3B (Strictly Read-Only on Source Assets).

Inspects:
  1. Approved Phase 3A body mesh (`data/blender/experimental/phase3/phase3_body.blend` & `phase3_landmarks.json`)
  2. Phase 2 Rigify rig (`data/blender/experimental/phase2_rigged_dancer.blend`)
  3. Existing 75-bone manifest (`data/blender/experimental/bone_mapping_manifest.json`)
  4. Actual Phase 2 GLB export behavior (`export_def_bones=True`) into `data/tmp/experimental/`
     including binary glTF JSON chunk & re-import hierarchy check
  5. Production GLB skeleton metadata (`frontend/public/models/natya_dancer.glb`, read-only JSON header parse)
  6. Phase 4.2 retargeting scenes (`phase4_2_retarget_01..04.blend`) control-bone conventions

Outputs ONLY:
  - `data/blender/experimental/phase3/phase3_rig_baseline.json`

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3_rig_audit.py"
"""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

PHASE3_BODY_BLEND = PHASE3_DIR / "phase3_body.blend"
PHASE3_LANDMARKS = PHASE3_DIR / "phase3_landmarks.json"
PHASE1_LANDMARKS = EXP_DIR / "phase1_joint_landmarks.json"
PHASE2_BLEND = EXP_DIR / "phase2_rigged_dancer.blend"
MANIFEST_JSON = EXP_DIR / "bone_mapping_manifest.json"
PROD_GLB = ROOT / "frontend" / "public" / "models" / "natya_dancer.glb"
PHASE42_CLIPS = [
    EXP_DIR / "phase4_2_retarget_01_nattadavu_araimandi.blend",
    EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend",
    EXP_DIR / "phase4_2_retarget_03_thaiyathaihi_combined.blend",
    EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend",
]

OUT_BASELINE = PHASE3_DIR / "phase3_rig_baseline.json"


def _ensure_d_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _read_glb_json(glb_path: Path) -> dict[str, Any]:
    """Read ONLY the JSON chunk header of a binary glTF 2.0 `.glb` file."""
    data = glb_path.read_bytes()
    if len(data) < 20:
        raise ValueError(f"Invalid GLB (<20 bytes): {glb_path}")
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError(f"Invalid GLB magic in {glb_path}: {magic!r}")
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != 0x4E4F534A:  # 'JSON'
        raise ValueError(f"First chunk is not JSON in {glb_path}: {hex(chunk_type)}")
    return json.loads(data[20 : 20 + chunk_len].decode("utf-8"))


def _vec_list(v: Vector, ndigits: int = 5) -> list[float]:
    return [round(float(v.x), ndigits), round(float(v.y), ndigits), round(float(v.z), ndigits)]


def _twist_offset_deg(parent_mat: Matrix, child_mat: Matrix) -> float:
    """Signed angle (deg) from parent's local +X to child's projected local +X around child's +Y axis."""
    cy = child_mat.col[1].to_3d().normalized()
    cx = child_mat.col[0].to_3d().normalized()
    px = parent_mat.col[0].to_3d().normalized()
    px_proj = px - cy * px.dot(cy)
    if px_proj.length < 1e-6:
        return 0.0
    px_proj.normalize()
    ang = math.degrees(px_proj.angle(cx, 0.0))
    sign = 1.0 if px_proj.cross(cx).dot(cy) >= 0.0 else -1.0
    return round(sign * ang, 3)


def _audit_phase3a_body() -> dict[str, Any]:
    bpy.ops.wm.open_mainfile(filepath=str(PHASE3_BODY_BLEND))
    objs = {o.name: o for o in bpy.data.objects}
    body = objs["HumanBody_Production"]
    v_coords = np.array([[v.co.x, v.co.y, v.co.z] for v in body.data.vertices], dtype=np.float64)

    p1_lm = json.loads(PHASE1_LANDMARKS.read_text(encoding="utf-8"))
    p3_lm = json.loads(PHASE3_LANDMARKS.read_text(encoding="utf-8"))
    lm_deltas: dict[str, Any] = {}
    for k in sorted(set(p1_lm.keys()) | set(p3_lm.keys())):
        if k in p1_lm and k in p3_lm:
            d = float(np.linalg.norm(np.array(p3_lm[k]) - np.array(p1_lm[k])))
            if d > 1e-5:
                lm_deltas[k] = {
                    "phase1": p1_lm[k],
                    "phase3": p3_lm[k],
                    "delta_mm": round(d * 1000.0, 4),
                }

    eye_centers: dict[str, Any] = {}
    for ename in ("Eye_L", "Eye_R"):
        eo = objs[ename]
        ec = np.mean([[v.co.x, v.co.y, v.co.z] for v in eo.data.vertices], axis=0)
        bb_min = np.min([[v.co.x, v.co.y, v.co.z] for v in eo.data.vertices], axis=0)
        bb_max = np.max([[v.co.x, v.co.y, v.co.z] for v in eo.data.vertices], axis=0)
        eye_centers[ename] = {
            "centroid_m": [round(float(x), 5) for x in ec],
            "bbox_min_m": [round(float(x), 5) for x in bb_min],
            "bbox_max_m": [round(float(x), 5) for x in bb_max],
        }

    return {
        "blend_path": str(PHASE3_BODY_BLEND.relative_to(ROOT)),
        "mesh_objects_active": sorted(
            o.name for o in bpy.data.objects
            if o.type == "MESH" and not o.hide_render
        ),
        "hidden_objects": sorted(o.name for o in bpy.data.objects if o.hide_render),
        "armatures_present": [o.name for o in bpy.data.objects if o.type == "ARMATURE"],
        "body_object": {
            "name": body.name,
            "vertices": len(body.data.vertices),
            "polygons": len(body.data.polygons),
            "modifiers": [m.name for m in body.modifiers],
            "world_matrix_is_identity": (body.matrix_world == Matrix.Identity(4)),
            "z_min_m": round(float(v_coords[:, 2].min()), 5),
            "z_max_m": round(float(v_coords[:, 2].max()), 5),
            "height_m": round(float(v_coords[:, 2].max() - v_coords[:, 2].min()), 5),
        },
        "eye_geometry_summary": eye_centers,
        "landmark_count_p1_vs_p3": {"phase1": len(p1_lm), "phase3": len(p3_lm)},
        "landmark_deltas_gt_0_01mm": lm_deltas,
    }


def _audit_phase2_rig_and_manifest() -> dict[str, Any]:
    bpy.ops.wm.open_mainfile(filepath=str(PHASE2_BLEND))
    rig = bpy.data.objects["Experimental_Dancer_Rig"]
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))

    all_bones = list(rig.data.bones)
    def_bones = [b for b in all_bones if b.use_deform]
    def_names = {b.name for b in def_bones}

    non_def_with_def_prefix = [b.name for b in all_bones if b.name.startswith("DEF-") and not b.use_deform]
    def_without_def_prefix = [b.name for b in def_bones if not b.name.startswith("DEF-")]

    # Inspect B-Bone segments
    bbone_gt1: list[dict[str, Any]] = []
    for b in def_bones:
        if int(b.bbone_segments) > 1:
            bbone_gt1.append({"bone": b.name, "bbone_segments": int(b.bbone_segments)})

    # Inspect immediate parent & resolved DEF-only parent
    org_or_helper_parents: list[dict[str, Any]] = []
    disconnected_within_def: list[dict[str, Any]] = []
    bone_details: list[dict[str, Any]] = []

    for b in def_bones:
        par_name = b.parent.name if b.parent else None
        is_helper_par = bool(par_name is not None and not (b.parent.use_deform and par_name.startswith("DEF-")))
        if is_helper_par:
            chain = []
            cur = b.parent
            while cur is not None:
                chain.append({"name": cur.name, "use_deform": bool(cur.use_deform)})
                if cur.use_deform and cur.name.startswith("DEF-"):
                    break
                cur = cur.parent
            org_or_helper_parents.append({
                "bone": b.name,
                "immediate_parent": par_name,
                "chain_to_nearest_def": chain,
                "use_connect": bool(b.use_connect),
            })
        elif b.parent is not None and not b.use_connect:
            dist_m = float((b.head_local - b.parent.tail_local).length)
            disconnected_within_def.append({
                "bone": b.name,
                "parent": par_name,
                "head_to_parent_tail_mm": round(dist_m * 1000.0, 4),
            })

        m = b.matrix_local
        _, roll = m.to_3x3().to_quaternion().to_swing_twist("Y")  # diagnostic only; real roll via EditBone below
        bone_details.append({
            "name": b.name,
            "length_m": round(float(b.length), 5),
            "head_m": _vec_list(b.head_local),
            "tail_m": _vec_list(b.tail_local),
            "immediate_parent": par_name,
            "use_connect": bool(b.use_connect),
            "use_inherit_rotation": bool(b.use_inherit_rotation),
            "inherit_scale": str(b.inherit_scale),
            "bbone_segments": int(b.bbone_segments),
            "local_x_world": _vec_list(m.col[0].to_3d().normalized(), 4),
            "local_y_world": _vec_list(m.col[1].to_3d().normalized(), 4),
            "local_z_world": _vec_list(m.col[2].to_3d().normalized(), 4),
        })

    # Symmetry check across bilateral DEF-.L / DEF-.R (before EDIT mode invalidates Bone pointers)
    sym_diffs_mm: list[dict[str, Any]] = []
    def_bone_names = [b.name for b in def_bones]
    for b in def_bones:
        if not b.name.endswith(".L") and ".L." not in b.name:
            continue
        r_name = b.name.replace(".L", ".R")
        rb = rig.data.bones.get(r_name)
        if not rb:
            sym_diffs_mm.append({"bone_L": b.name, "missing_R": True})
            continue
        mir_h = Vector((-b.head_local.x, b.head_local.y, b.head_local.z))
        mir_t = Vector((-b.tail_local.x, b.tail_local.y, b.tail_local.z))
        dh = float((mir_h - rb.head_local).length) * 1000.0
        dt = float((mir_t - rb.tail_local).length) * 1000.0
        if max(dh, dt) > 0.05:
            sym_diffs_mm.append({"bone_L": b.name, "bone_R": r_name, "head_err_mm": round(dh, 4), "tail_err_mm": round(dt, 4)})

    # Snapshot bone matrix_local before Edit Mode changes pointer table
    bone_mats = {bname: rig.data.bones[bname].matrix_local.copy() for bname in def_bone_names}
    for s in ("L", "R"):
        for cn in (f"upper_arm_fk.{s}", f"forearm_fk.{s}", f"hand_fk.{s}"):
            bone_mats[cn] = rig.data.bones[cn].matrix_local.copy()

    # Measure true EditBone.roll and anatomical axis transitions in Edit Mode
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb = rig.data.edit_bones
    edit_rolls = {bname: round(math.degrees(float(eb[bname].roll)), 4) for bname in def_bone_names}

    # Key chain transition twist offsets (twist angle around child Y axis)
    chain_pairs = [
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
    transitions: list[dict[str, Any]] = []
    for p_n, c_n in chain_pairs:
        pm = bone_mats[p_n]
        cm = bone_mats[c_n]
        transitions.append({
            "parent": p_n,
            "child": c_n,
            "parent_edit_roll_deg": edit_rolls[p_n],
            "child_edit_roll_deg": edit_rolls[c_n],
            "local_x_twist_offset_deg": _twist_offset_deg(pm, cm),
            "parent_local_x": _vec_list(pm.col[0].to_3d().normalized(), 4),
            "child_local_x": _vec_list(cm.col[0].to_3d().normalized(), 4),
            "parent_local_z": _vec_list(pm.col[2].to_3d().normalized(), 4),
            "child_local_z": _vec_list(cm.col[2].to_3d().normalized(), 4),
        })

    # FK Control vs DEF twist offsets too
    ctrl_transitions = []
    for s in ("L", "R"):
        for pc, cc in ((f"upper_arm_fk.{s}", f"forearm_fk.{s}"), (f"forearm_fk.{s}", f"hand_fk.{s}")):
            pm = bone_mats[pc]
            cm = bone_mats[cc]
            ctrl_transitions.append({
                "parent_ctrl": pc,
                "child_ctrl": cc,
                "parent_edit_roll_deg": round(math.degrees(float(eb[pc].roll)), 4),
                "child_edit_roll_deg": round(math.degrees(float(eb[cc].roll)), 4),
                "local_x_twist_offset_deg": _twist_offset_deg(pm, cm),
            })

    bpy.ops.object.mode_set(mode="OBJECT")

    for bd in bone_details:
        bd["edit_roll_deg"] = edit_rolls[bd["name"]]

    # Modifier preserve_volume check on Phase 2 meshes
    p2_mods = []
    for o in bpy.data.objects:
        if o.type == "MESH":
            for m in o.modifiers:
                if m.type == "ARMATURE":
                    p2_mods.append({
                        "object": o.name,
                        "modifier": m.name,
                        "preserve_volume": bool(m.use_deform_preserve_volume),
                    })

    # Manifest parity
    man_names = [e["blender_deform_bone"] for e in manifest["bones"]]
    man_set = set(man_names)

    return {
        "rig_name": rig.name,
        "total_bones": len(all_bones),
        "def_bone_count": len(def_bones),
        "manifest_deform_count": len(man_names),
        "manifest_matches_actual_def_set": (man_set == def_names),
        "non_def_with_def_prefix": non_def_with_def_prefix,
        "def_without_def_prefix": def_without_def_prefix,
        "bbone_segments_gt_1_count": len(bbone_gt1),
        "bbone_segments_gt_1": bbone_gt1,
        "org_or_helper_parent_count": len(org_or_helper_parents),
        "org_or_helper_parents": org_or_helper_parents,
        "disconnected_within_def": disconnected_within_def,
        "key_transitions": transitions,
        "ctrl_transitions": ctrl_transitions,
        "symmetry_anomalies_gt_0_05mm": sym_diffs_mm,
        "phase2_armature_modifiers": p2_mods,
        "bones_summary": bone_details,
    }


def _audit_phase2_glb_export_behavior() -> dict[str, Any]:
    """Export Phase 2 `Experimental_Dancer_Rig` + `HumanBody_Base` to a disposable temp GLB
    under `data/tmp/experimental/` and inspect BOTH the raw glTF JSON and fresh Blender re-import.
    """
    bpy.ops.wm.open_mainfile(filepath=str(PHASE2_BLEND))
    rig = bpy.data.objects["Experimental_Dancer_Rig"]
    body = bpy.data.objects["HumanBody_Base"]

    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = rig

    tmp_glb = TMP_DIR / "phase2_rig_export_probe.glb"
    if tmp_glb.exists():
        tmp_glb.unlink()

    bpy.ops.export_scene.gltf(
        filepath=str(tmp_glb),
        export_format="GLB",
        use_selection=True,
        export_def_bones=True,
        export_animations=False,
        export_skins=True,
        export_apply=False,
    )

    gltf_json = _read_glb_json(tmp_glb)
    nodes = gltf_json.get("nodes", [])
    skins = gltf_json.get("skins", [])
    skin0 = skins[0] if skins else {}
    skin_joints = skin0.get("joints", [])
    joint_names = [nodes[ji].get("name") for ji in skin_joints]

    # Build child -> parent map from glTF node graph
    gltf_parent: dict[int, int] = {}
    for ni, n in enumerate(nodes):
        for ci in n.get("children", []):
            gltf_parent[ci] = ni

    helper_joints_in_skin = [n for n in joint_names if not n.startswith("DEF-")]
    def_roots_in_gltf = [
        nodes[ji].get("name")
        for ji in skin_joints
        if nodes[gltf_parent.get(ji, -1)].get("name") not in joint_names
    ]

    # Check actual exported glTF parent of every joint
    joint_hierarchy = []
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    man_parents = {e["blender_deform_bone"]: e["parent_deform_bone"] for e in manifest["bones"]}
    parent_mismatches_vs_manifest: list[dict[str, Any]] = []
    for ji in skin_joints:
        jname = nodes[ji].get("name")
        pi = gltf_parent.get(ji)
        pname = nodes[pi].get("name") if pi is not None else None
        joint_hierarchy.append({"joint": jname, "gltf_parent_node": pname})
        expected_p = man_parents.get(jname)
        if pname != expected_p:
            parent_mismatches_vs_manifest.append({
                "joint": jname,
                "actual_gltf_parent": pname,
                "manifest_expected_parent": expected_p,
            })

    # Check re-import in clean factory startup scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(tmp_glb))
    reimp_arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    reimp_report: dict[str, Any] = {"armature_count": len(reimp_arms)}
    if reimp_arms:
        ra = reimp_arms[0]
        rbones = list(ra.data.bones)
        reimp_report.update({
            "armature_name": ra.name,
            "matrix_world_translation": _vec_list(ra.matrix_world.translation),
            "matrix_world_scale": _vec_list(ra.matrix_world.to_scale()),
            "imported_bone_count": len(rbones),
            "imported_bone_names": [b.name for b in rbones],
            "non_def_imported": [b.name for b in rbones if not b.name.startswith("DEF-")],
            "roots_imported": [b.name for b in rbones if b.parent is None],
        })

    return {
        "probe_glb_path": str(tmp_glb.relative_to(ROOT)),
        "gltf_nodes_total": len(nodes),
        "gltf_node_names": [n.get("name") for n in nodes],
        "skin_count": len(skins),
        "skin_joint_count": len(skin_joints),
        "helper_joints_in_skin": helper_joints_in_skin,
        "skin_skeleton_root_node": nodes[skin0["skeleton"]].get("name") if "skeleton" in skin0 else None,
        "def_roots_in_gltf": def_roots_in_gltf,
        "parent_mismatches_vs_manifest_count": len(parent_mismatches_vs_manifest),
        "parent_mismatches_vs_manifest": parent_mismatches_vs_manifest,
        "reimport_check": reimp_report,
    }


def _audit_production_glb_readonly() -> dict[str, Any]:
    if not PROD_GLB.is_file():
        return {"exists": False}
    gltf = _read_glb_json(PROD_GLB)
    nodes = gltf.get("nodes", [])
    skins = gltf.get("skins", [])
    s0 = skins[0] if skins else {}
    joints = s0.get("joints", [])
    return {
        "exists": True,
        "size_bytes": PROD_GLB.stat().st_size,
        "nodes_total": len(nodes),
        "skin_count": len(skins),
        "skin0_joint_count": len(joints),
        "skin0_first15_joints": [nodes[j].get("name") for j in joints[:15]],
        "meshes": [m.get("name") for m in gltf.get("meshes", [])],
        "animations_count": len(gltf.get("animations", [])),
    }


def _audit_phase42_rig_usage() -> dict[str, Any]:
    clips_summary: list[dict[str, Any]] = []
    for p in PHASE42_CLIPS:
        if not p.is_file():
            clips_summary.append({"clip": p.name, "exists": False})
            continue
        bpy.ops.wm.open_mainfile(filepath=str(p))
        rig = bpy.data.objects["Experimental_Dancer_Rig"]
        act = rig.animation_data.action if rig.animation_data else None
        keyed_bones: set[str] = set()
        if act:
            # Blender 5 layered action fcurves check safely
            if hasattr(act, "layers") and act.layers:
                for lyr in act.layers:
                    for strip in lyr.strips:
                        if hasattr(strip, "channelbags"):
                            for cb in strip.channelbags:
                                for fc in cb.fcurves:
                                    dp = fc.data_path
                                    if dp.startswith('pose.bones["'):
                                        keyed_bones.add(dp.split('"')[1])
            elif hasattr(act, "fcurves"):
                for fc in act.fcurves:
                    dp = fc.data_path
                    if dp.startswith('pose.bones["'):
                        keyed_bones.add(dp.split('"')[1])

        ik_fk_state = {}
        for s in ("L", "R"):
            ap = rig.pose.bones.get(f"upper_arm_parent.{s}")
            lp = rig.pose.bones.get(f"thigh_parent.{s}")
            ik_fk_state[s] = {
                "arm_IK_FK": float(ap.get("IK_FK", -1.0)) if ap else None,
                "arm_IK_Stretch": float(ap.get("IK_Stretch", -1.0)) if ap else None,
                "leg_IK_FK": float(lp.get("IK_FK", -1.0)) if lp else None,
                "leg_IK_Stretch": float(lp.get("IK_Stretch", -1.0)) if lp else None,
            }

        clips_summary.append({
            "clip": p.name,
            "exists": True,
            "frame_range": [bpy.context.scene.frame_start, bpy.context.scene.frame_end],
            "fps": bpy.context.scene.render.fps,
            "keyed_control_bones_count": len(keyed_bones),
            "keyed_control_bones": sorted(keyed_bones),
            "ik_fk_state": ik_fk_state,
        })
    return {"clips": clips_summary}


def main() -> None:
    _ensure_d_temp()
    report = {
        "schema_version": "1.0",
        "phase": "Stage A Deep Rig Baseline Audit",
        "blender_version": bpy.app.version_string,
        "phase3a_body": _audit_phase3a_body(),
        "phase2_rig_baseline": _audit_phase2_rig_and_manifest(),
        "phase2_glb_export_probe": _audit_phase2_glb_export_behavior(),
        "production_glb_readonly": _audit_production_glb_readonly(),
        "phase42_retarget_usage": _audit_phase42_rig_usage(),
    }
    OUT_BASELINE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    p2 = report["phase2_rig_baseline"]
    glb = report["phase2_glb_export_probe"]
    print("PHASE3_RIG_AUDIT_OK:", json.dumps({
        "phase3a_verts": report["phase3a_body"]["body_object"]["vertices"],
        "p2_total_bones": p2["total_bones"],
        "p2_def_bones": p2["def_bone_count"],
        "p2_bbone_gt1": p2["bbone_segments_gt_1_count"],
        "p2_org_helper_parents": p2["org_or_helper_parent_count"],
        "p2_disconnected_within_def": len(p2["disconnected_within_def"]),
        "forearm_hand_transitions": [
            (t["parent"], t["child"], t["local_x_twist_offset_deg"])
            for t in p2["key_transitions"]
            if "forearm" in t["parent"] or "hand" in t["child"]
        ],
        "glb_skin_joints": glb["skin_joint_count"],
        "glb_helper_leaks": glb["helper_joints_in_skin"],
        "glb_parent_mismatches_vs_manifest": glb["parent_mismatches_vs_manifest_count"],
        "reimport_bones": glb["reimport_check"].get("imported_bone_count"),
        "reimport_roots": glb["reimport_check"].get("roots_imported"),
    }, indent=2))


if __name__ == "__main__":
    main()
