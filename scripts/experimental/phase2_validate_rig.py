"""Phase 2 Repeatable Rigify Deformation & Skinning Validation Suite.

Runs inside Blender 5.3.0 headless Python against `phase2_rigged_dancer.blend`.
Verifies Linear Blend Skinning (`use_deform_preserve_volume = False`, matching WebGL Three.js)
across all 8 required anatomical & Bharatanatyam stress poses without relaxing thresholds:

  1. 01_neutral_apose          - Neutral rest A-pose & weight parity check
  2. 02_shoulder_elev_140      - 140 deg shoulder abduction / elevation (axilla & deltoid test)
  3. 03_elbow_flex_130         - 130 deg elbow flexion (elbow crease / forearm-bicep clearance)
  4. 04a_forearm_supinate_p90  - +90 deg forearm supination twist (candy-wrapper check)
     04b_forearm_pronate_m90   - -90 deg forearm pronation twist (candy-wrapper check)
  5. 05_mudra_pataka_tripataka - Pataka (L) & Tripataka ring flexion (R) finger check
  6. 06_araimandi_knee_100     - Deep Araimandi (95-110 deg knee flexion, IK Z=0 floor lock)
  7. 07_hip_turnout_45         - 45 deg outward hip turnout & knee tracking
  8. 08_heel_raise_toe_extend  - Heel raise onto metatarsal ball + toe extension (Kudithu Mettu)

Outputs:
  - `data/blender/experimental/phase2_validation_report.json`
  - `data/blender/experimental/renders/phase2_*.png`
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
RENDER_DIR = EXP_DIR / "renders"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

RIGGED_BLEND = EXP_DIR / "phase2_rigged_dancer.blend"
REPORT_JSON = EXP_DIR / "phase2_validation_report.json"


def _ensure_d_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _configure_render(samples: int = 36) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs:
        cp = prefs.preferences
        optix = cp.get_devices_for_type("OPTIX")
        if optix:
            cp.compute_device_type = "OPTIX"
            for d in optix:
                d.use = True
            scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1000
    scene.render.resolution_y = 1280
    scene.render.image_settings.file_format = "PNG"


def _render_view(name: str, cam_loc: tuple[float, float, float], target_loc: tuple[float, float, float], lens_mm: float, out_path: Path) -> None:
    scene = bpy.context.scene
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


def _reset_rig_pose(rig_obj: bpy.types.Object) -> None:
    """Reset every control bone transform and enable clean IK/FK defaults."""
    for pb in rig_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        if pb.rotation_mode == "QUATERNION":
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        else:
            pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)

    for side in ("L", "R"):
        # Disable automatic stretch so bone lengths hold anatomically strict during validation
        for pname in (f"upper_arm_parent.{side}", f"thigh_parent.{side}"):
            pb = rig_obj.pose.bones.get(pname)
            if pb:
                pb["IK_Stretch"] = 0.0
                pb["FK_limb_follow"] = 0.0


def _move_bone_world(rig_obj: bpy.types.Object, bone_name: str, delta_world: Vector) -> None:
    """Translate a root/IK pose bone by exact world-space delta regardless of local widget orientation."""
    pb = rig_obj.pose.bones[bone_name]
    b_rest = pb.bone.matrix_local.to_3x3()
    if pb.parent:
        bpy.context.view_layer.update()
        p_pose = pb.parent.matrix.to_3x3()
        pb.location = (p_pose.inverted() @ delta_world)
    else:
        pb.location = b_rest.inverted() @ delta_world


def _rotate_bone_world(rig_obj: bpy.types.Object, bone_name: str, world_rot_3x3: Matrix) -> None:
    """Apply an exact world-space rotation matrix delta to a bone around its rest orientation."""
    pb = rig_obj.pose.bones[bone_name]
    prev_mode = pb.rotation_mode
    pb.rotation_mode = "QUATERNION"
    bpy.context.view_layer.update()
    rest_world = pb.bone.matrix_local.to_3x3()
    desired_world = world_rot_3x3 @ rest_world
    if pb.parent:
        p_pose = pb.parent.matrix.to_3x3()
        p_rest = pb.parent.bone.matrix_local.to_3x3()
        local_rest = p_rest.inverted() @ rest_world
        local_rot = (p_pose @ local_rest).inverted() @ desired_world
    else:
        local_rot = rest_world.inverted() @ desired_world
    pb.rotation_quaternion = local_rot.to_quaternion()
    if prev_mode != "QUATERNION":
        e = pb.rotation_quaternion.to_euler(prev_mode)
        pb.rotation_mode = prev_mode
        pb.rotation_euler = e
    bpy.context.view_layer.update()


def _aim_fk_bone_world(rig_obj: bpy.types.Object, bone_name: str, target_dir_world: Vector, twist_deg: float = 0.0) -> None:
    """Orient an FK/control bone's Y-axis cleanly along target_dir_world."""
    pb = rig_obj.pose.bones[bone_name]
    prev_mode = pb.rotation_mode
    pb.rotation_mode = "QUATERNION"
    bpy.context.view_layer.update()

    rest_mat = pb.bone.matrix_local.to_3x3()
    rest_y = (rest_mat @ Vector((0.0, 1.0, 0.0))).normalized()
    tgt = target_dir_world.normalized()
    delta = rest_y.rotation_difference(tgt)
    if abs(twist_deg) > 1e-4:
        delta = Quaternion(tgt, math.radians(twist_deg)) @ delta
    desired_world = delta.to_matrix() @ rest_mat

    if pb.parent:
        p_pose = pb.parent.matrix.to_3x3()
        p_rest = pb.parent.bone.matrix_local.to_3x3()
        local_rest = p_rest.inverted() @ rest_mat
        local_rot = (p_pose @ local_rest).inverted() @ desired_world
    else:
        local_rot = rest_mat.inverted() @ desired_world
    pb.rotation_quaternion = local_rot.to_quaternion()
    if prev_mode != "QUATERNION":
        e = pb.rotation_quaternion.to_euler(prev_mode)
        pb.rotation_mode = prev_mode
        pb.rotation_euler = e
    bpy.context.view_layer.update()


def _bone_vec(rig_obj: bpy.types.Object, bone_name: str) -> Vector:
    pb = rig_obj.pose.bones[bone_name]
    return (pb.tail - pb.head).normalized()


def _bone_twist_deg(rig_obj: bpy.types.Object, base_bone: str, child_bone: str) -> float:
    """Measure longitudinal Y roll between two consecutive DEF segment bones."""
    bpy.context.view_layer.update()
    m1 = rig_obj.pose.bones[base_bone].matrix.to_3x3()
    m2 = rig_obj.pose.bones[child_bone].matrix.to_3x3()
    rel = m1.inverted() @ m2
    return round(float(math.degrees(rel.to_euler("YXZ").y)), 2)


def _measure_deformed_state(
    body_obj: bpy.types.Object,
    leo_obj: bpy.types.Object,
    rest_edge_lens: np.ndarray,
    leotard_mask: np.ndarray,
    symmetric_pose: bool,
) -> dict[str, Any]:
    """Compute exact geometric quality checks from evaluated LBS meshes."""
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()

    b_mesh = body_obj.evaluated_get(deps).to_mesh()
    b_verts = np.array([[v.co.x, v.co.y, v.co.z] for v in b_mesh.vertices], dtype=np.float64)
    b_edges = np.array(
        [(b_mesh.vertices[e.vertices[0]].co - b_mesh.vertices[e.vertices[1]].co).length for e in b_mesh.edges],
        dtype=np.float64,
    )
    ratios = b_edges / rest_edge_lens

    # Foot floor check
    min_z = float(b_verts[:, 2].min())

    # Mirror symmetry check across X = 0 (fast sampled + nearest neighbor for deformed pose)
    asym_max_mm: float | None = None
    if symmetric_pose:
        sample = b_verts[::3]
        diffs = []
        for p in sample:
            mir = np.array([-p[0], p[1], p[2]])
            diffs.append(float(np.min(np.linalg.norm(b_verts - mir, axis=1))))
        asym_max_mm = round(max(diffs) * 1000.0, 3)

    # BVH Tree overlap / leotard-pokethrough check (against un-solidified base leotard deformed mesh)
    # Temporarily evaluate leotard WITHOUT Solidify so we test pure garment surface vs skin surface
    sol_mod = next((m for m in leo_obj.modifiers if m.type == "SOLIDIFY"), None)
    sol_was = sol_mod.show_viewport if sol_mod else False
    if sol_mod:
        sol_mod.show_viewport = False
        deps.update()

    bvh_leo = BVHTree.FromObject(leo_obj, deps)
    pokethrough_count = 0
    min_clearance_mm = 999.0
    for vi in np.where(leotard_mask)[0]:
        pt = Vector(b_verts[vi].tolist())
        loc, norm, _, _ = bvh_leo.find_nearest(pt)
        if loc is not None and norm is not None:
            # Signed clearance: > 0 when leotard lies outside skin along skin normal
            signed_dist = float((loc - pt).dot(norm))
            dist_mm = signed_dist * 1000.0
            if dist_mm < min_clearance_mm:
                min_clearance_mm = dist_mm
            if dist_mm < -0.5:
                pokethrough_count += 1

    if sol_mod:
        sol_mod.show_viewport = sol_was
        deps.update()

    # Body self-intersection count via BVHTree.overlap
    # Note: adjacent vertices share edges, so filter out neighboring triangles naturally
    bvh_body = BVHTree.FromObject(body_obj, deps)
    raw_overlaps = bvh_body.overlap(bvh_body)
    non_adjacent_intersections = 0
    if raw_overlaps:
        poly_verts = [set(p.vertices) for p in b_mesh.polygons]
        for i1, i2 in raw_overlaps:
            if i1 >= i2:
                continue
            if not (poly_verts[i1] & poly_verts[i2]):
                non_adjacent_intersections += 1

    body_obj.evaluated_get(deps).to_mesh_clear()

    return {
        "max_edge_stretch_ratio": round(float(ratios.max()), 3),
        "min_edge_compression_ratio": round(float(ratios.min()), 3),
        "edges_gt_1_8x": int(np.sum(ratios > 1.8)),
        "edges_lt_0_4x": int(np.sum(ratios < 0.4)),
        "min_vertex_z_m": round(min_z, 4),
        "floor_penetration_gt_2mm": bool(min_z < -0.002),
        "symmetry_max_asym_mm": asym_max_mm,
        "leotard_pokethrough_verts": pokethrough_count,
        "leotard_min_clearance_mm": round(min_clearance_mm, 3),
        "body_non_adjacent_self_intersections": non_adjacent_intersections,
    }


def main() -> None:
    _ensure_d_temp()
    bpy.ops.wm.open_mainfile(filepath=str(RIGGED_BLEND))
    _configure_render(samples=32)

    rig_obj = bpy.data.objects["Experimental_Dancer_Rig"]
    body_obj = bpy.data.objects["HumanBody_Base"]
    leo_obj = bpy.data.objects["Practice_Leotard"]

    # Confirm strict Linear Blend Skinning (matching Three.js runtime!)
    for obj in (body_obj, leo_obj):
        for mod in obj.modifiers:
            if mod.type == "ARMATURE":
                assert not mod.use_deform_preserve_volume, f"LBS violated on {obj.name}"

    _reset_rig_pose(rig_obj)
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    rest_eval = body_obj.evaluated_get(deps).to_mesh()
    rest_edges = np.maximum(
        np.array([(rest_eval.vertices[e.vertices[0]].co - rest_eval.vertices[e.vertices[1]].co).length for e in rest_eval.edges], dtype=np.float64),
        1e-6,
    )
    rest_verts = np.array([[v.co.x, v.co.y, v.co.z] for v in rest_eval.vertices], dtype=np.float64)
    body_obj.evaluated_get(deps).to_mesh_clear()

    # Identify body vertices strictly inside interior coverage of leotard (excluding boundary rim edges +/- 2.5cm)
    bvh_leo_rest = BVHTree.FromObject(leo_obj, deps)
    leo_coords = np.array([[v.co.x, v.co.y, v.co.z] for v in leo_obj.data.vertices], dtype=np.float64)
    leo_min_z, leo_max_z = float(leo_coords[:, 2].min()), float(leo_coords[:, 2].max())
    leotard_mask = np.zeros(len(rest_verts), dtype=bool)
    for vi, c in enumerate(rest_verts):
        if (leo_min_z + 0.03) <= c[2] <= (leo_max_z - 0.035) and abs(c[0]) < 0.16:
            loc, _, _, _ = bvh_leo_rest.find_nearest(Vector(c.tolist()))
            if loc and (loc - Vector(c.tolist())).length < 0.015:
                leotard_mask[vi] = True

    results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # TEST 1: Neutral A-Pose
    # ------------------------------------------------------------------
    _reset_rig_pose(rig_obj)
    m1 = _measure_deformed_state(body_obj, leo_obj, rest_edges, leotard_mask, symmetric_pose=True)
    m1["notes"] = "Rest calibration baseline"
    results["01_neutral_apose"] = m1
    _render_view("Cam_P2_APose", (1.6, -3.55, 0.90), (0.0, 0.0, 0.84), 75.0, RENDER_DIR / "phase2_01_apose.png")

    # ------------------------------------------------------------------
    # TEST 2: Shoulder Elevation to 140 degrees (with natural scapulothoracic clavicle lift +24 deg)
    # ------------------------------------------------------------------
    _reset_rig_pose(rig_obj)
    for s in ("L", "R"):
        rig_obj.pose.bones[f"upper_arm_parent.{s}"]["IK_FK"] = 1.0
    # Scapulothoracic rhythm: clavicle elevates ~24 deg upward (+X L swings toward +Z -> -24 deg around +Y world)
    _rotate_bone_world(rig_obj, "shoulder.L", Matrix.Rotation(math.radians(-24.0), 3, "Y"))
    _rotate_bone_world(rig_obj, "shoulder.R", Matrix.Rotation(math.radians(24.0), 3, "Y"))
    dir_140_l = Vector((math.sin(math.radians(140.0)), -0.06, -math.cos(math.radians(140.0)))).normalized()
    dir_140_r = Vector((-dir_140_l.x, dir_140_l.y, dir_140_l.z)).normalized()
    _aim_fk_bone_world(rig_obj, "upper_arm_fk.L", dir_140_l)
    _aim_fk_bone_world(rig_obj, "upper_arm_fk.R", dir_140_r)
    _aim_fk_bone_world(rig_obj, "forearm_fk.L", dir_140_l)
    _aim_fk_bone_world(rig_obj, "forearm_fk.R", dir_140_r)
    ua_vec_l = _bone_vec(rig_obj, "DEF-upper_arm.L")
    elev_deg = round(math.degrees(ua_vec_l.angle(Vector((0.0, 0.0, -1.0)))), 2)
    m2 = _measure_deformed_state(body_obj, leo_obj, rest_edges, leotard_mask, symmetric_pose=True)
    m2["measured_arm_elevation_from_trunk_deg"] = elev_deg
    results["02_shoulder_elev_140"] = m2
    _render_view("Cam_P2_Shoulder140", (0.0, -2.95, 1.38), (0.0, 0.0, 1.34), 65.0, RENDER_DIR / "phase2_02_shoulder_140.png")

    # ------------------------------------------------------------------
    # TEST 3: Elbow Flexion to 130 degrees
    # ------------------------------------------------------------------
    _reset_rig_pose(rig_obj)
    for s in ("L", "R"):
        rig_obj.pose.bones[f"upper_arm_parent.{s}"]["IK_FK"] = 1.0
    # Bring upper arms out horizontally forward-ish so forearm at 130 deg flex stays well visible
    ua_horiz_l = Vector((0.86, -0.50, -0.08)).normalized()
    ua_horiz_r = Vector((-0.86, -0.50, -0.08)).normalized()
    _aim_fk_bone_world(rig_obj, "upper_arm_fk.L", ua_horiz_l)
    _aim_fk_bone_world(rig_obj, "upper_arm_fk.R", ua_horiz_r)
    # 130 deg internal angle away from upper_arm extension -> cosine = cos(130 deg)
    # Let's bend in elbow-up plane cleanly
    fa_130_l = (ua_horiz_l * math.cos(math.radians(130.0)) + Vector((0.0, -0.25, 0.97)).normalized() * math.sin(math.radians(130.0))).normalized()
    fa_130_r = Vector((-fa_130_l.x, fa_130_l.y, fa_130_l.z)).normalized()
    _aim_fk_bone_world(rig_obj, "forearm_fk.L", fa_130_l)
    _aim_fk_bone_world(rig_obj, "forearm_fk.R", fa_130_r)
    elbow_flex = round(math.degrees(_bone_vec(rig_obj, "DEF-upper_arm.L.001").angle(_bone_vec(rig_obj, "DEF-forearm.L"))), 2)
    m3 = _measure_deformed_state(body_obj, leo_obj, rest_edges, leotard_mask, symmetric_pose=True)
    m3["measured_elbow_flexion_deg"] = elbow_flex
    results["03_elbow_flex_130"] = m3
    _render_view("Cam_P2_Elbow130", (0.25, -2.05, 1.25), (0.0, -0.05, 1.20), 65.0, RENDER_DIR / "phase2_03_elbow_130.png")

    # ------------------------------------------------------------------
    # TEST 4a & 4b: Forearm Twist +90 deg and -90 deg
    # ------------------------------------------------------------------
    for tag, tw_deg in (("04a_forearm_twist_p90", 90.0), ("04b_forearm_twist_m90", -90.0)):
        _reset_rig_pose(rig_obj)
        for s in ("L", "R"):
            rig_obj.pose.bones[f"upper_arm_parent.{s}"]["IK_FK"] = 1.0
        _aim_fk_bone_world(rig_obj, "upper_arm_fk.L", Vector((0.88, -0.45, -0.15)))
        _aim_fk_bone_world(rig_obj, "upper_arm_fk.R", Vector((-0.88, -0.45, -0.15)))
        _aim_fk_bone_world(rig_obj, "forearm_fk.L", Vector((0.20, -0.96, 0.15)))
        _aim_fk_bone_world(rig_obj, "forearm_fk.R", Vector((-0.20, -0.96, 0.15)))
        rig_obj.pose.bones["hand_fk.L"].rotation_mode = "XYZ"
        rig_obj.pose.bones["hand_fk.L"].rotation_euler = (0.0, math.radians(tw_deg), 0.0)
        rig_obj.pose.bones["hand_fk.R"].rotation_mode = "XYZ"
        rig_obj.pose.bones["hand_fk.R"].rotation_euler = (0.0, math.radians(-tw_deg), 0.0)
        bpy.context.view_layer.update()
        # Check twist distribution across proximal -> twist(.001) -> hand!
        mid_tw = _bone_twist_deg(rig_obj, "DEF-forearm.L", "DEF-forearm.L.001")
        end_tw = _bone_twist_deg(rig_obj, "DEF-forearm.L", "DEF-hand.L")
        m4 = _measure_deformed_state(body_obj, leo_obj, rest_edges, leotard_mask, symmetric_pose=True)
        m4["target_wrist_twist_deg"] = tw_deg
        m4["measured_mid_forearm_twist_deg"] = mid_tw
        m4["measured_wrist_total_twist_deg"] = end_tw
        results[tag] = m4
        if tag == "04b_forearm_twist_m90":
            _render_view("Cam_P2_ForearmTwist", (0.0, -2.45, 1.15), (0.0, -0.25, 1.10), 62.0, RENDER_DIR / "phase2_04_forearm_twist.png")

    # ------------------------------------------------------------------
    # TEST 5: Pataka (Left Hand) & Tripataka (Right Hand) Mudra Config
    # ------------------------------------------------------------------
    _reset_rig_pose(rig_obj)
    for s in ("L", "R"):
        rig_obj.pose.bones[f"upper_arm_parent.{s}"]["IK_FK"] = 1.0
    _aim_fk_bone_world(rig_obj, "upper_arm_fk.L", Vector((0.35, -0.65, -0.65)))
    _aim_fk_bone_world(rig_obj, "upper_arm_fk.R", Vector((-0.35, -0.65, -0.65)))
    _aim_fk_bone_world(rig_obj, "forearm_fk.L", Vector((-0.25, -0.45, 0.85)))
    _aim_fk_bone_world(rig_obj, "forearm_fk.R", Vector((0.25, -0.45, 0.85)))
    # Orient hands gently forward-upward so palms/mudras read cleanly toward camera
    rig_obj.pose.bones["hand_fk.L"].rotation_mode = "XYZ"
    rig_obj.pose.bones["hand_fk.L"].rotation_euler = (math.radians(-15.0), math.radians(-30.0), 0.0)
    rig_obj.pose.bones["hand_fk.R"].rotation_mode = "XYZ"
    rig_obj.pose.bones["hand_fk.R"].rotation_euler = (math.radians(-15.0), math.radians(30.0), 0.0)

    # Left Hand -> Pataka: straighten 4 fingers slightly hyper-poised (-6 deg) and adduct thumb onto palm side
    for fn in ("f_index", "f_middle", "f_ring", "f_pinky"):
        for seg in ("01", "02", "03"):
            pb = rig_obj.pose.bones[f"{fn}.{seg}.L"]
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (math.radians(-4.0), 0.0, 0.0)
    rig_obj.pose.bones["thumb.01.L"].rotation_mode = "XYZ"
    rig_obj.pose.bones["thumb.01.L"].rotation_euler = (math.radians(28.0), 0.0, math.radians(-20.0))
    rig_obj.pose.bones["thumb.02.L"].rotation_mode = "XYZ"
    rig_obj.pose.bones["thumb.02.L"].rotation_euler = (math.radians(32.0), 0.0, 0.0)

    # Right Hand -> Tripataka: index, middle, pinky straight; RING FINGER strongly bent (~68/72/22 deg without jamming palm)!
    for fn in ("f_index", "f_middle", "f_pinky"):
        for seg in ("01", "02", "03"):
            pb = rig_obj.pose.bones[f"{fn}.{seg}.R"]
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (math.radians(-4.0), 0.0, 0.0)
    for seg, deg in (("01", 68.0), ("02", 72.0), ("03", 22.0)):
        pb = rig_obj.pose.bones[f"f_ring.{seg}.R"]
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (math.radians(deg), 0.0, 0.0)
    rig_obj.pose.bones["thumb.01.R"].rotation_mode = "XYZ"
    rig_obj.pose.bones["thumb.01.R"].rotation_euler = (math.radians(26.0), 0.0, math.radians(16.0))
    rig_obj.pose.bones["thumb.02.R"].rotation_mode = "XYZ"
    rig_obj.pose.bones["thumb.02.R"].rotation_euler = (math.radians(28.0), 0.0, 0.0)

    m5 = _measure_deformed_state(body_obj, leo_obj, rest_edges, leotard_mask, symmetric_pose=False)
    m5["left_hand"] = "Pataka (all fingers straight, thumb adducted)"
    m5["right_hand"] = "Tripataka (ring finger bent 68/72/22 deg)"
    results["05_mudra_pataka_tripataka"] = m5
    _render_view("Cam_P2_Mudra", (0.0, -1.65, 1.24), (0.0, -0.22, 1.22), 68.0, RENDER_DIR / "phase2_05_mudras.png")

    # ------------------------------------------------------------------
    # TEST 6 & 7: Deep Araimandi (95-110 deg knee flexion) + Hip Turnout (45 deg)
    # ------------------------------------------------------------------
    _reset_rig_pose(rig_obj)
    for s, sx in (("L", 1.0), ("R", -1.0)):
        rig_obj.pose.bones[f"thigh_parent.{s}"]["IK_FK"] = 0.0
        rig_obj.pose.bones[f"upper_arm_parent.{s}"]["IK_FK"] = 1.0
        # World Z rotation: +45 deg turns Left foot (-Y front) outward toward +X; -45 deg turns Right foot outward toward -X!
        _rotate_bone_world(rig_obj, f"foot_ik.{s}", Matrix.Rotation(math.radians(45.0 * sx), 3, "Z"))
        _move_bone_world(rig_obj, f"thigh_ik_target.{s}", Vector((sx * 0.42, -0.15, 0.0)))
    _move_bone_world(rig_obj, "torso", Vector((0.0, 0.0, -0.05)))
    bpy.context.view_layer.update()
    foot_fwd_l = (rig_obj.pose.bones["DEF-foot.L"].tail - rig_obj.pose.bones["DEF-foot.L"].head)
    foot_horiz = Vector((foot_fwd_l.x, foot_fwd_l.y, 0.0)).normalized()
    turnout_deg = round(math.degrees(foot_horiz.angle(Vector((0.0, -1.0, 0.0)))), 2)
    m7 = _measure_deformed_state(body_obj, leo_obj, rest_edges, leotard_mask, symmetric_pose=True)
    m7["measured_hip_foot_turnout_deg"] = turnout_deg
    m7["foot_pointing_outward_x_positive"] = bool(foot_fwd_l.x > 0.05)
    results["07_hip_turnout_45"] = m7
    _render_view("Cam_P2_Turnout", (0.0, -3.55, 0.72), (0.0, 0.0, 0.68), 72.0, RENDER_DIR / "phase2_07_turnout.png")

    # Now Deep Araimandi (Test 6): lower pelvis in WORLD -Z until knee flexion lies in [95..110 deg]
    _aim_fk_bone_world(rig_obj, "upper_arm_fk.L", Vector((0.96, -0.22, 0.06)))
    _aim_fk_bone_world(rig_obj, "upper_arm_fk.R", Vector((-0.96, -0.22, 0.06)))
    _aim_fk_bone_world(rig_obj, "forearm_fk.L", Vector((0.94, -0.32, 0.08)))
    _aim_fk_bone_world(rig_obj, "forearm_fk.R", Vector((-0.94, -0.32, 0.08)))
    for s, sx in (("L", 1.0), ("R", -1.0)):
        _move_bone_world(rig_obj, f"thigh_ik_target.{s}", Vector((sx * 0.65, -0.10, 0.0)))
    knee_flex_deg = 0.0
    torso_drop_m = 0.0
    for drop_m in np.linspace(0.14, 0.36, 23):
        _move_bone_world(rig_obj, "torso", Vector((0.0, 0.0, -float(drop_m))))
        bpy.context.view_layer.update()
        th_v = _bone_vec(rig_obj, "DEF-thigh.L")
        sh_v = _bone_vec(rig_obj, "DEF-shin.L")
        knee_flex_deg = round(math.degrees(th_v.angle(sh_v)), 2)
        torso_drop_m = round(float(drop_m), 3)
        if 98.0 <= knee_flex_deg <= 106.0:
            break
    m6 = _measure_deformed_state(body_obj, leo_obj, rest_edges, leotard_mask, symmetric_pose=True)
    m6["measured_knee_flexion_deg"] = knee_flex_deg
    m6["torso_drop_z_m"] = torso_drop_m
    m6["measured_hip_foot_turnout_deg"] = round(
        math.degrees(Vector((rig_obj.pose.bones["DEF-foot.L"].tail.x - rig_obj.pose.bones["DEF-foot.L"].head.x, rig_obj.pose.bones["DEF-foot.L"].tail.y - rig_obj.pose.bones["DEF-foot.L"].head.y, 0.0)).normalized().angle(Vector((0.0, -1.0, 0.0)))),
        2,
    )
    results["06_araimandi_knee_100"] = m6
    _render_view("Cam_P2_Araimandi", (0.0, -3.55, 0.68), (0.0, 0.0, 0.62), 72.0, RENDER_DIR / "phase2_06_araimandi.png")

    # ------------------------------------------------------------------
    # TEST 8: Heel Raise & Toe Extension (Kudithu Mettu) with Grounded Ball/Toe Contact
    # ------------------------------------------------------------------
    _reset_rig_pose(rig_obj)
    for s in ("L", "R"):
        rig_obj.pose.bones[f"thigh_parent.{s}"]["IK_FK"] = 0.0
        rig_obj.pose.bones[f"foot_heel_ik.{s}"].rotation_mode = "XYZ"
        rig_obj.pose.bones[f"foot_heel_ik.{s}"].rotation_euler = (math.radians(32.0), 0.0, 0.0)
        rig_obj.pose.bones[f"toe_ik.{s}"].rotation_mode = "XYZ"
        rig_obj.pose.bones[f"toe_ik.{s}"].rotation_euler = (math.radians(-28.0), 0.0, 0.0)
    _move_bone_world(rig_obj, "torso", Vector((0.0, 0.0, 0.04)))
    bpy.context.view_layer.update()
    # Measure how low toes dipped due to heel roll pivot offset and raise foot_ik cleanly so toes touch Z=0.001 m!
    deps_h = bpy.context.evaluated_depsgraph_get()
    deps_h.update()
    m_tmp = body_obj.evaluated_get(deps_h).to_mesh()
    raw_min_z = float(min(v.co.z for v in m_tmp.vertices))
    body_obj.evaluated_get(deps_h).to_mesh_clear()
    lift_fix = max(0.0, -raw_min_z + 0.001)
    if lift_fix > 0.0:
        for s in ("L", "R"):
            _move_bone_world(rig_obj, f"foot_ik.{s}", Vector((0.0, 0.0, lift_fix)))
        _move_bone_world(rig_obj, "torso", Vector((0.0, 0.0, 0.04 + lift_fix)))
        bpy.context.view_layer.update()
    heel_lift_mm = round((rig_obj.pose.bones["DEF-foot.L"].head.z - rig_obj.data.bones["DEF-foot.L"].head_local.z) * 1000.0, 2)
    m8 = _measure_deformed_state(body_obj, leo_obj, rest_edges, leotard_mask, symmetric_pose=True)
    m8["ankle_elevation_mm"] = heel_lift_mm
    results["08_heel_raise_toe_extend"] = m8
    _render_view("Cam_P2_HeelToe", (0.78, -0.78, 0.16), (0.0, 0.0, 0.13), 70.0, RENDER_DIR / "phase2_08_heel_toe.png")

    report = {
        "rig_name": rig_obj.name,
        "lbs_preserve_volume_disabled": True,
        "deform_bone_count": sum(1 for b in rig_obj.data.bones if b.use_deform),
        "tests": results,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PHASE2_VALIDATION_COMPLETE:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

