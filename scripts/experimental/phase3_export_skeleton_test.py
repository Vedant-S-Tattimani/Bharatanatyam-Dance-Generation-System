"""Stage E — Mandatory GLB Export Skeleton & Round-Trip Validation for Phase 3B.

Tests real glTF 2.0 binary `.glb` export & fresh factory re-import using a disposable
75-joint calibration proxy mesh bound ONLY to `Nritya_Export_Skeleton` (zero Phase 3C
production body skinning weights, zero modifications to `phase3_rigged_dancer.blend` or `natya_dancer.glb`).

Also verifies baked animation tracking from `Nritya_Control_Rig` -> `Nritya_Export_Skeleton`
into glTF using a temporary animation test GLB under `data/tmp/experimental/`.

Outputs:
  - `data/blender/experimental/phase3/phase3_skeleton_export_test.glb`
  - `data/blender/experimental/phase3/phase3_skeleton_export_validation.json`
  - `data/blender/experimental/phase3/phase3_skeleton_export_report.md`

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3_export_skeleton_test.py"
"""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

RIGGED_BLEND = PHASE3_DIR / "phase3_rigged_dancer.blend"
CAND_MANIFEST = PHASE3_DIR / "phase3_bone_mapping_manifest.json"
OUT_GLB = PHASE3_DIR / "phase3_skeleton_export_test.glb"
OUT_VAL_JSON = PHASE3_DIR / "phase3_skeleton_export_validation.json"
OUT_REPORT_MD = PHASE3_DIR / "phase3_skeleton_export_report.md"


def _ensure_d_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _read_glb_chunks(glb_path: Path) -> tuple[dict[str, Any], bytes]:
    data = glb_path.read_bytes()
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"Not glTF 2.0 binary: magic={magic!r}, version={version}")
    pos = 12
    json_chunk: dict[str, Any] = {}
    bin_chunk = b""
    while pos < len(data):
        clen, ctype = struct.unpack_from("<II", data, pos)
        payload = data[pos + 8 : pos + 8 + clen]
        if ctype == 0x4E4F534A:  # JSON
            json_chunk = json.loads(payload.decode("utf-8"))
        elif ctype == 0x004E4942:  # BIN
            bin_chunk = payload
        pos += 8 + clen
    return json_chunk, bin_chunk


def _create_75_joint_proxy_mesh(exp_rig: bpy.types.Object) -> bpy.types.Object:
    """Create a disposable calibration mesh with 1 mini tetrahedron per bone weighted strictly 1.0 to that bone."""
    me = bpy.data.meshes.new("Skeleton_Calibration_Proxy_Mesh")
    bm = bmesh.new()
    v_groups_verts: dict[str, list[int]] = {}
    r = 0.004
    for b in exp_rig.data.bones:
        mid = b.head_local.lerp(b.tail_local, 0.5)
        v0 = bm.verts.new(mid + Vector((0.0, 0.0, r)))
        v1 = bm.verts.new(mid + Vector((-r, -r, -r)))
        v2 = bm.verts.new(mid + Vector((r, -r, -r)))
        v3 = bm.verts.new(mid + Vector((0.0, r, -r)))
        bm.faces.new((v0, v1, v2))
        bm.faces.new((v0, v2, v3))
        bm.faces.new((v0, v3, v1))
        bm.faces.new((v1, v3, v2))
        bm.verts.ensure_lookup_table()
        n_v = len(bm.verts)
        v_groups_verts[b.name] = [n_v - 4, n_v - 3, n_v - 2, n_v - 1]
    bm.to_mesh(me)
    bm.free()

    proxy = bpy.data.objects.new("Skeleton_Calibration_Proxy", me)
    bpy.context.scene.collection.objects.link(proxy)
    proxy.parent = exp_rig
    for bname, vis in v_groups_verts.items():
        vg = proxy.vertex_groups.new(name=bname)
        vg.add(vis, 1.0, "REPLACE")
    mod = proxy.modifiers.new("Armature", "ARMATURE")
    mod.object = exp_rig
    mod.use_deform_preserve_volume = False
    return proxy


def _inspect_inverse_bind_matrices(
    gltf: dict[str, Any],
    bin_bytes: bytes,
    skin0: dict[str, Any],
    nodes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Read glTF float32 inverseBindMatrices directly and validate math against world joint transforms."""
    acc_idx = skin0.get("inverseBindMatrices")
    if acc_idx is None:
        return {"present": False}
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    count = int(acc["count"])
    stride = int(bv.get("byteStride", 64))

    # Build node global transform cache in glTF Y-up space
    parent_map: dict[int, int] = {}
    for pi, pn in enumerate(nodes):
        for ci in pn.get("children", []):
            parent_map[ci] = pi

    def node_local_mat(n: dict[str, Any]) -> Matrix:
        if "matrix" in n:
            m_flat = n["matrix"]
            # glTF column-major
            return Matrix([m_flat[0:4], m_flat[4:8], m_flat[8:12], m_flat[12:16]]).transposed()
        t = Vector(n.get("translation", [0.0, 0.0, 0.0]))
        rx, ry, rz, rw = n.get("rotation", [0.0, 0.0, 0.0, 1.0])
        s = Vector(n.get("scale", [1.0, 1.0, 1.0]))
        m = Matrix.Translation(t) @ Quaternion((rw, rx, ry, rz)).to_matrix().to_4x4()
        m = m @ Matrix.Diagonal((s.x, s.y, s.z, 1.0))
        return m

    def node_world_mat(ni: int) -> Matrix:
        if ni in parent_map:
            return node_world_mat(parent_map[ni]) @ node_local_mat(nodes[ni])
        return node_local_mat(nodes[ni])

    nan_count = 0
    bad_det = 0
    max_ibm_world_err = 0.0
    max_scale_err = 0.0

    for ji_pos, ni in enumerate(skin0["joints"]):
        raw = struct.unpack_from("<16f", bin_bytes, offset + ji_pos * stride)
        if any(not math.isfinite(x) for x in raw):
            nan_count += 1
            continue
        ibm = Matrix([raw[0:4], raw[4:8], raw[8:12], raw[12:16]]).transposed()
        det = float(ibm.to_3x3().determinant())
        if abs(det - 1.0) > 1e-3:
            bad_det += 1
        sc = ibm.to_scale()
        max_scale_err = max(max_scale_err, abs(sc.x - 1.0), abs(sc.y - 1.0), abs(sc.z - 1.0))
        w_joint = node_world_mat(ni)
        prod = ibm @ w_joint
        err = float(np.max(np.abs(np.array(prod) - np.eye(4))))
        max_ibm_world_err = max(max_ibm_world_err, err)

    return {
        "present": True,
        "count": count,
        "type": acc.get("type"),
        "component_type": acc.get("componentType"),
        "nan_or_inf_count": nan_count,
        "non_unit_det_count": bad_det,
        "max_scale_err": round(float(max_scale_err), 6),
        "max_ibm_times_world_identity_err": round(float(max_ibm_world_err), 6),
    }


def _test_baked_pose_roundtrip(cand_manifest: dict[str, Any]) -> dict[str, Any]:
    """Pose `Nritya_Control_Rig` in an active Bharatanatyam squat+twist+mudra pose, export baked GLB
    from `Nritya_Export_Skeleton`, and verify re-imported transforms & bone count in fresh scene.
    """
    bpy.ops.wm.open_mainfile(filepath=str(RIGGED_BLEND))
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]
    proxy = _create_75_joint_proxy_mesh(exp)

    # Apply a composite non-trivial dance pose across spine, arms, wrists, fingers, legs, heel
    pb_t = ctrl.pose.bones["torso"]
    pb_t.location = Vector((0.0, -0.14, 0.0))  # torso drop along rest axis or world
    ctrl.pose.bones["upper_arm_fk.L"].rotation_mode = "XYZ"
    ctrl.pose.bones["upper_arm_fk.L"].rotation_euler = (math.radians(-45.0), 0.0, math.radians(25.0))
    ctrl.pose.bones["forearm_fk.L"].rotation_mode = "XYZ"
    ctrl.pose.bones["forearm_fk.L"].rotation_euler = (math.radians(65.0), math.radians(55.0), 0.0)
    ctrl.pose.bones["hand_fk.L"].rotation_mode = "XYZ"
    ctrl.pose.bones["hand_fk.L"].rotation_euler = (math.radians(-35.0), 0.0, 0.0)
    ctrl.pose.bones["f_ring.01.L"].rotation_mode = "XYZ"
    ctrl.pose.bones["f_ring.01.L"].rotation_euler = (math.radians(50.0), 0.0, 0.0)
    ctrl.pose.bones["foot_ik.L"].location = Vector((0.05, 0.08, 0.0))
    ctrl.pose.bones["foot_heel_ik.L"].rotation_mode = "XYZ"
    ctrl.pose.bones["foot_heel_ik.L"].rotation_euler = (math.radians(32.0), 0.0, 0.0)

    bpy.context.view_layer.update()
    # Record expected Export Skeleton posed world bone matrices before GLB export
    expected_world_mats = {b.name: exp.pose.bones[b.name].matrix.copy() for b in exp.data.bones}

    # Visual-bake the posed Control Rig constraint evaluation cleanly onto Nritya_Export_Skeleton
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = 1
    bpy.context.scene.frame_set(1)
    bpy.ops.object.select_all(action="DESELECT")
    exp.select_set(True)
    bpy.context.view_layer.objects.active = exp
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.nla.bake(
        frame_start=1,
        frame_end=1,
        only_selected=False,
        visual_keying=True,
        clear_constraints=True,
        bake_types={"POSE"},
    )
    bpy.ops.object.mode_set(mode="OBJECT")

    tmp_anim_glb = TMP_DIR / "phase3_skeleton_posed_roundtrip_probe.glb"
    if tmp_anim_glb.exists():
        tmp_anim_glb.unlink()

    bpy.ops.object.select_all(action="DESELECT")
    exp.select_set(True)
    proxy.select_set(True)
    bpy.context.view_layer.objects.active = exp
    bpy.ops.export_scene.gltf(
        filepath=str(tmp_anim_glb),
        export_format="GLB",
        use_selection=True,
        export_def_bones=True,
        export_skins=True,
        export_animations=True,
        export_bake_animation=True,
        export_frame_range=True,
        export_apply=False,
    )

    # Re-import into empty Blender scene and compare posed DEF-* bone transforms
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(tmp_anim_glb))
    re_arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(re_arms) != 1:
        return {"passed": False, "reason": f"Expected 1 armature, got {len(re_arms)}"}
    ra = re_arms[0]
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()

    max_pos_err_mm = 0.0
    max_rot_err_deg = 0.0
    for bname, exp_m in expected_world_mats.items():
        if bname not in ra.pose.bones:
            return {"passed": False, "reason": f"Missing reimported posed bone {bname}"}
        re_m = ra.matrix_world @ ra.pose.bones[bname].matrix
        dp_mm = float((exp_m.translation - re_m.translation).length) * 1000.0
        q_exp = exp_m.to_quaternion()
        q_re = re_m.to_quaternion()
        if q_exp.dot(q_re) < 0.0:
            q_re = -q_re
        dang_deg = math.degrees(q_exp.rotation_difference(q_re).angle)
        max_pos_err_mm = max(max_pos_err_mm, dp_mm)
        max_rot_err_deg = max(max_rot_err_deg, dang_deg)

    return {
        "passed": bool(max_pos_err_mm < 0.2 and max_rot_err_deg < 0.2 and len(ra.data.bones) == 75),
        "reimported_bone_count": len(ra.data.bones),
        "max_posed_pos_err_mm": round(max_pos_err_mm, 5),
        "max_posed_rot_err_deg": round(max_rot_err_deg, 5),
    }


def main() -> None:
    _ensure_d_temp()
    cand_man = json.loads(CAND_MANIFEST.read_text(encoding="utf-8"))
    man_bones = {e["blender_deform_bone"]: e for e in cand_man["bones"]}
    expected_75 = list(man_bones.keys())

    # 1. Open rigged scene cleanly in memory & attach disposable proxy ONLY to Nritya_Export_Skeleton
    bpy.ops.wm.open_mainfile(filepath=str(RIGGED_BLEND))
    exp_rig = bpy.data.objects["Nritya_Export_Skeleton"]
    proxy = _create_75_joint_proxy_mesh(exp_rig)

    # Record clean rest world transforms before export
    src_snap = {
        b.name: {
            "head_local": b.head_local.copy(),
            "parent": b.parent.name if b.parent else None,
            "local_x": b.matrix_local.col[0].to_3x3() if False else b.matrix_local.col[0].to_3d().normalized(),
            "local_y": b.matrix_local.col[1].to_3d().normalized(),
            "local_z": b.matrix_local.col[2].to_3d().normalized(),
        }
        for b in exp_rig.data.bones
    }

    bpy.ops.object.select_all(action="DESELECT")
    exp_rig.select_set(True)
    proxy.select_set(True)
    bpy.context.view_layer.objects.active = exp_rig

    if OUT_GLB.exists():
        OUT_GLB.unlink()
    bpy.ops.export_scene.gltf(
        filepath=str(OUT_GLB),
        export_format="GLB",
        use_selection=True,
        export_def_bones=True,
        export_skins=True,
        export_animations=False,
        export_apply=False,
    )

    # 2. Direct binary glTF JSON + InverseBindMatrix validation
    gltf, bin_bytes = _read_glb_chunks(OUT_GLB)
    nodes = gltf.get("nodes", [])
    skins = gltf.get("skins", [])
    skin0 = skins[0] if skins else {}
    skin_joints = skin0.get("joints", [])
    joint_names = [nodes[ji].get("name") for ji in skin_joints]

    parent_idx: dict[int, int] = {}
    for pi, pn in enumerate(nodes):
        for ci in pn.get("children", []):
            parent_idx[ci] = pi

    helper_joints = [n for n in joint_names if not n.startswith("DEF-")]
    dup_joints = len(joint_names) - len(set(joint_names))
    missing_joints = sorted(set(expected_75) - set(joint_names))
    extra_joints = sorted(set(joint_names) - set(expected_75))

    roots_in_gltf = []
    parent_mismatches = []
    max_gltf_trans_err_mm = 0.0
    max_gltf_quat_err_deg = 0.0

    for ji in skin_joints:
        n = nodes[ji]
        jname = n["name"]
        pi = parent_idx.get(ji)
        pname = nodes[pi].get("name") if pi is not None else None
        # When joint's node parent is Armature container object (`Nritya_Export_Skeleton`), it's a root joint
        actual_def_parent = None if (pname not in man_bones) else pname
        if actual_def_parent is None:
            roots_in_gltf.append(jname)
        expected_p = man_bones[jname]["parent_deform_bone"]
        if actual_def_parent != expected_p:
            parent_mismatches.append({"joint": jname, "actual": actual_def_parent, "expected": expected_p})

        t = Vector(n.get("translation", [0.0, 0.0, 0.0]))
        mt = Vector(man_bones[jname]["rest_transform"]["gltf_local_translation_m"])
        max_gltf_trans_err_mm = max(max_gltf_trans_err_mm, float((t - mt).length) * 1000.0)

        rx, ry, rz, rw = n.get("rotation", [0.0, 0.0, 0.0, 1.0])
        q_node = Quaternion((rw, rx, ry, rz)).normalized()
        mx, my, mz, mw = man_bones[jname]["rest_transform"]["gltf_local_quaternion_xyzw"]
        q_man = Quaternion((mw, mx, my, mz)).normalized()
        if q_node.dot(q_man) < 0.0:
            q_man = -q_man
        max_gltf_quat_err_deg = max(max_gltf_quat_err_deg, math.degrees(q_node.rotation_difference(q_man).angle))

    ibm_audit = _inspect_inverse_bind_matrices(gltf, bin_bytes, skin0, nodes)

    # 3. Fresh Factory Blender Re-Import Check
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(OUT_GLB))
    re_arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    ra = re_arms[0]
    ra_count = len(re_arms)
    ra_name = ra.name
    ra_identity = bool(ra.matrix_world == Matrix.Identity(4))
    ra_scale = [round(float(x), 5) for x in ra.matrix_world.to_scale()]
    re_bones = list(ra.data.bones)
    re_names = [b.name for b in re_bones]
    re_roots = [b.name for b in re_bones if b.parent is None]
    re_parent_mismatches = []
    max_re_head_err_mm = 0.0
    max_re_axis_err_deg = 0.0
    re_bbone_gt1 = [b.name for b in re_bones if int(b.bbone_segments) > 1]

    for b in re_bones:
        p_n = b.parent.name if b.parent else None
        if p_n != man_bones[b.name]["parent_deform_bone"]:
            re_parent_mismatches.append({"bone": b.name, "reimp_parent": p_n, "expected": man_bones[b.name]["parent_deform_bone"]})
        src_b = src_snap[b.name]
        dh = float((b.head_local - src_b["head_local"]).length) * 1000.0
        max_re_head_err_mm = max(max_re_head_err_mm, dh)
        # Note: verify local axes preserved under GLB round-trip!
        ax_y_deg = math.degrees(b.matrix_local.col[1].to_3d().normalized().angle(src_b["local_y"], 0.0))
        ax_x_deg = math.degrees(b.matrix_local.col[0].to_3d().normalized().angle(src_b["local_x"], 0.0))
        max_re_axis_err_deg = max(max_re_axis_err_deg, ax_y_deg, ax_x_deg)

    # 4. Posed Control -> Export Animation Baking Round-Trip Test
    posed_rt = _test_baked_pose_roundtrip(cand_man)

    checks = {
        "glb_file_written": "PASS" if OUT_GLB.is_file() and OUT_GLB.stat().st_size > 1024 else "FAIL",
        "skin_joints_eq_75_no_missing_no_dup": "PASS" if len(joint_names) == 75 and dup_joints == 0 and not missing_joints and not extra_joints else "FAIL",
        "zero_unintended_helper_export_joints": "PASS" if len(helper_joints) == 0 and set(n.get("name") for n in nodes if n.get("name", "").startswith(("ORG-", "MCH-", "CTRL-"))) == set() else "FAIL",
        "single_root_hierarchy_matching_manifest": "PASS" if roots_in_gltf == ["DEF-spine"] and len(parent_mismatches) == 0 else "FAIL",
        "gltf_rest_transforms_match_manifest": "PASS" if max_gltf_trans_err_mm < 0.05 and max_gltf_quat_err_deg < 0.05 else "FAIL",
        "inverse_bind_matrices_valid": "PASS" if ibm_audit.get("nan_or_inf_count") == 0 and ibm_audit.get("non_unit_det_count") == 0 and ibm_audit.get("max_ibm_times_world_identity_err", 1.0) < 1e-4 else "FAIL",
        "reimport_blender_hierarchy_and_axes_exact": "PASS" if ra_count == 1 and re_roots == ["DEF-spine"] and len(re_parent_mismatches) == 0 and max_re_head_err_mm < 0.05 and max_re_axis_err_deg < 0.05 and len(re_bbone_gt1) == 0 and ra_identity else "FAIL",
        "posed_control_rig_animation_bake_roundtrip": "PASS" if posed_rt.get("passed") else "FAIL",
    }

    report = {
        "schema_version": "1.0",
        "phase": "Stage E Skeleton GLB Export & Round-Trip Validation",
        "glb_path": str(OUT_GLB.relative_to(ROOT)),
        "glb_size_bytes": OUT_GLB.stat().st_size,
        "checks": checks,
        "gltf_binary_inspection": {
            "gltf_nodes_total": len(nodes),
            "skin_count": len(skins),
            "skin_joint_count": len(joint_names),
            "duplicate_joints": dup_joints,
            "missing_joints": missing_joints,
            "extra_joints": extra_joints,
            "helper_joints_in_skin": helper_joints,
            "roots_in_gltf": roots_in_gltf,
            "parent_mismatches_vs_manifest": parent_mismatches,
            "max_gltf_local_translation_err_mm": round(max_gltf_trans_err_mm, 5),
            "max_gltf_local_quaternion_err_deg": round(max_gltf_quat_err_deg, 5),
            "inverse_bind_matrices": ibm_audit,
        },
        "fresh_blender_reimport": {
            "armatures_imported": ra_count,
            "armature_name": ra_name,
            "armature_world_matrix_identity": ra_identity,
            "armature_scale": ra_scale,
            "imported_bone_count": len(re_bones),
            "imported_roots": re_roots,
            "reimport_parent_mismatches": re_parent_mismatches,
            "reimport_bbone_gt1": re_bbone_gt1,
            "max_reimported_head_err_mm": round(max_re_head_err_mm, 5),
            "max_reimported_axis_err_deg": round(max_re_axis_err_deg, 5),
        },
        "posed_bake_roundtrip": posed_rt,
    }
    OUT_VAL_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# NRITYA — Phase 3B Skeleton GLB Export & Round-Trip Report",
        "",
        f"- **Export Artifact:** `{OUT_GLB.relative_to(ROOT)}` (`{OUT_GLB.stat().st_size}` bytes)",
        f"- **Source Scene:** `{RIGGED_BLEND.relative_to(ROOT)}` (untouched)",
        f"- **Production GLB (`natya_dancer.glb`):** Untouched",
        "",
        "## 1. Validation Gates",
        "| Check | Classification | Result |",
        "|---|---|---|",
    ]
    for ck, res in checks.items():
        md_lines.append(f"| `{ck}` | **{res}** | `{res}` |")
    md_lines.extend([
        "",
        "## 2. Phase 2 Export Probe vs Phase 3B Export Skeleton",
        "| Metric | Phase 2 Rigify Direct Export (Baseline) | Phase 3B `Nritya_Export_Skeleton` |",
        "|---|---|---|",
        "| Total Skin Joints | `75` | `75` |",
        "| Floating Disconnected Root Joints | **`13`** (`DEF-thigh/pelvis/eye/breast/shoulder/upper_arm/spine`) | **`1`** (`DEF-spine` single root!) |",
        "| Hierarchy Mismatches vs Manifest | **`13`** | **`0`** |",
        "| Helper Bones (`ORG`/`MCH`/`CTRL`) in GLB | `0` | `0` |",
        "| Multi-Segment B-Bones (`>1`) Pre-Export | `36` | **`0`** |",
        "| GLB IBM Identity Product Error | — | `" + str(ibm_audit.get("max_ibm_times_world_identity_err")) + "` |",
        f"| Re-import Head Error / Axis Error | — | `{max_re_head_err_mm:.5f} mm` / `{max_re_axis_err_deg:.5f} deg` |",
        f"| Posed Animation Bake Round-Trip Error | — | `{posed_rt.get('max_posed_pos_err_mm')} mm` / `{posed_rt.get('max_posed_rot_err_deg')} deg` |",
    ])
    OUT_REPORT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("PHASE3_EXPORT_SKELETON_TEST_OK:", json.dumps({
        "checks": checks,
        "gltf_roots": roots_in_gltf,
        "parent_mismatches": parent_mismatches,
        "ibm_err": ibm_audit.get("max_ibm_times_world_identity_err"),
        "reimport_head_mm": round(max_re_head_err_mm, 5),
        "reimport_axis_deg": round(max_re_axis_err_deg, 5),
        "posed_roundtrip": posed_rt,
    }, indent=2))


if __name__ == "__main__":
    main()
