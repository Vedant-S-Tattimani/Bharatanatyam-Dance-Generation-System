"""Phase 1 Experimental Humanoid Preparation, Anatomical Audit & Preliminary Deformation Test.

Isolated strictly inside experimental paths on D: (`data/blender/experimental/`).
Never touches existing production rigs, GLBs, frontend, or backend pipelines.

Workflow executed under Blender 5.3.0 headless Python:
  1. Load verified CC0 MakeHuman HM08 `base.obj` + `basemesh_vertex_groups.json`.
  2. Apply verified CC0 young-adult female phenotype targets in native OBJ coords.
  3. Symmetrize vertices mathematically across X = 0 (`hm08.mirror` / nearest X-pair).
  4. Convert decimeter Y-up coords to Blender meter Z-up (`1 BU = 1 m`, soles at `Z = 0`),
     facing `-Y`, and verify clean symmetrical neutral A-pose (`~45 deg` arms).
  5. Separate clean `HumanBody_Base` (`body`), `Eye_L`, `Eye_R`, `UpperTeeth`,
     `LowerTeeth`, `Tongue`, and discard helper proxies after extracting exact `joint-*`
     centers to `phase1_joint_landmarks.json`.
  6. Generate a fitted sleeveless mid-thigh `Practice_Leotard` from clean upper/mid-thigh
     body quads so knees, ankles, toes, shoulders, elbows, wrists, and hands stay exposed
     for anatomical inspection.
  7. Compute mesh topology, quad ratios, non-manifold checks, and anthropometric ratios
     into `phase1_audit_metrics.json`, then save `phase1_dancer_apose.blend`.
  8. Save a separate `phase1_deform_test.blend` using a temporary minimal diagnostic FK
     armature (`DIAG_FK_TEST_ARMATURE` — NOT final Rigify) to stress-test shoulders,
     elbows, forearm twist, fingers, hips, deep Araimandi knees, ankles, and toes,
     capturing automated deformation diagnostics and studio renders.
"""

from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
ASSET_DIR = EXP_DIR / "assets" / "mpfb2_cc0"
RENDER_DIR = EXP_DIR / "renders"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

APOSE_BLEND = EXP_DIR / "phase1_dancer_apose.blend"
DEFORM_BLEND = EXP_DIR / "phase1_deform_test.blend"
METRICS_JSON = EXP_DIR / "phase1_audit_metrics.json"
LANDMARKS_JSON = EXP_DIR / "phase1_joint_landmarks.json"

# Balanced young-adult South Asian female phenotype blend from CC0 macro targets
TARGET_WEIGHTS: dict[str, float] = {
    "targets/asian-female-young.target.gz": 0.55,
    "targets/caucasian-female-young.target.gz": 0.30,
    "targets/african-female-young.target.gz": 0.15,
}
TARGET_HEIGHT_M = 1.64


def _ensure_d_drive_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _expand_groups(vg_map: dict[str, list[list[int]]], keys: tuple[str, ...]) -> set[int]:
    out: set[int] = set()
    for k in keys:
        for span in vg_map.get(k, []):
            out.update(range(int(span[0]), int(span[1]) + 1))
    return out


def _parse_obj(obj_path: Path) -> tuple[np.ndarray, list[tuple[float, float]], list[list[tuple[int, int | None]]], dict[str, list[int]]]:
    """Parse raw MakeHuman OBJ vertices, UVs, faces, and OBJ group memberships."""
    verts: list[list[float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[list[tuple[int, int | None]]] = []
    group_faces: dict[str, list[int]] = {}
    cur_group = "default"

    with obj_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("vt "):
                parts = line.split()
                uvs.append((float(parts[1]), float(parts[2])))
            elif line.startswith("g "):
                cur_group = line[2:].strip()
            elif line.startswith("f "):
                face_refs: list[tuple[int, int | None]] = []
                for tok in line.split()[1:]:
                    items = tok.split("/")
                    vi = int(items[0]) - 1
                    ti = int(items[1]) - 1 if len(items) > 1 and items[1] else None
                    face_refs.append((vi, ti))
                f_idx = len(faces)
                faces.append(face_refs)
                group_faces.setdefault(cur_group, []).append(f_idx)

    return np.asarray(verts, dtype=np.float64), uvs, faces, group_faces


def _apply_targets(verts: np.ndarray) -> np.ndarray:
    """Apply MakeHuman .target.gz offsets in native decimeter OBJ coordinates."""
    out = verts.copy()
    for rel_path, weight in TARGET_WEIGHTS.items():
        tpath = ASSET_DIR / rel_path
        if not tpath.is_file():
            raise FileNotFoundError(f"Missing verified target file: {tpath}")
        raw_txt = gzip.decompress(tpath.read_bytes()).decode("utf-8")
        for line in raw_txt.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            idx = int(parts[0])
            if 0 <= idx < len(out):
                out[idx, 0] += weight * float(parts[1])
                out[idx, 1] += weight * float(parts[2])
                out[idx, 2] += weight * float(parts[3])
    return out


def _symmetrize_subrange(verts: np.ndarray, indices: list[int]) -> float:
    """Enforce strict X-symmetry on vertex index subrange in-place, returning residual error."""
    arr = verts[indices]
    n = len(indices)
    # Pair positive-X vertices with nearest mirrored negative-X candidate inside same subrange
    used = np.zeros(n, dtype=bool)
    pos_order = np.argsort(-np.abs(arr[:, 0]))
    for i in pos_order:
        if used[i]:
            continue
        x = arr[i, 0]
        if abs(x) < 1e-4:
            arr[i, 0] = 0.0
            used[i] = True
            continue
        mir = np.array([-x, arr[i, 1], arr[i, 2]])
        dists = np.linalg.norm(arr - mir, axis=1)
        dists[used] = 1e9
        j = int(np.argmin(dists))
        if j != i and dists[j] < 0.08:
            avg_x = 0.5 * (abs(arr[i, 0]) + abs(arr[j, 0]))
            avg_y = 0.5 * (arr[i, 1] + arr[j, 1])
            avg_z = 0.5 * (arr[i, 2] + arr[j, 2])
            s_i = 1.0 if arr[i, 0] >= 0 else -1.0
            arr[i] = [s_i * avg_x, avg_y, avg_z]
            arr[j] = [-s_i * avg_x, avg_y, avg_z]
            used[i] = True
            used[j] = True
        else:
            used[i] = True

    verts[indices] = arr
    # Verify max mirror mismatch
    max_err = 0.0
    for i in range(n):
        mir = np.array([-arr[i, 0], arr[i, 1], arr[i, 2]])
        d = float(np.min(np.linalg.norm(arr - mir, axis=1)))
        if d > max_err:
            max_err = d
    return max_err


def _obj_to_blender_coords(verts: np.ndarray, body_indices: list[int]) -> tuple[np.ndarray, float]:
    """Scale decimeters -> meters, align Y-up OBJ to Z-up Blender (-Y forward), plant soles at Z=0."""
    body_pts = verts[body_indices]
    cur_h_dm = float(body_pts[:, 1].max() - body_pts[:, 1].min())
    scale = (TARGET_HEIGHT_M / max(cur_h_dm, 1e-4))
    y_min = float(body_pts[:, 1].min())

    bl = np.empty_like(verts)
    bl[:, 0] = verts[:, 0] * scale
    bl[:, 1] = -verts[:, 2] * scale
    bl[:, 2] = (verts[:, 1] - y_min) * scale
    return bl, scale


def _create_submesh_object(
    name: str,
    verts_bl: np.ndarray,
    uvs: list[tuple[float, float]],
    faces: list[list[tuple[int, int | None]]],
    face_ids: list[int],
    collection: bpy.types.Collection,
    material: bpy.types.Material,
    smooth: bool = True,
) -> bpy.types.Object:
    """Create a clean compacted Blender mesh object from selected OBJ faces."""
    used_v: dict[int, int] = {}
    compact_verts: list[tuple[float, float, float]] = []
    compact_faces: list[list[int]] = []
    compact_uvs: list[list[tuple[float, float]]] = []

    for fid in face_ids:
        f_refs = faces[fid]
        out_f: list[int] = []
        out_uv: list[tuple[float, float]] = []
        for vi, ti in f_refs:
            if vi not in used_v:
                used_v[vi] = len(compact_verts)
                c = verts_bl[vi]
                compact_verts.append((float(c[0]), float(c[1]), float(c[2])))
            out_f.append(used_v[vi])
            out_uv.append(uvs[ti] if (ti is not None and ti < len(uvs)) else (0.0, 0.0))
        compact_faces.append(out_f)
        compact_uvs.append(out_uv)

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(compact_verts, [], compact_faces)
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for p_idx, poly in enumerate(mesh.polygons):
        p_uvs = compact_uvs[p_idx]
        for l_offset, loop_idx in enumerate(poly.loop_indices):
            uv_layer.data[loop_idx].uv = p_uvs[l_offset]
        poly.use_smooth = smooth

    mesh.validate(verbose=False)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def _make_material(name: str, rgba: tuple[float, float, float, float], roughness: float, metallic: float = 0.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return mat


def _make_eye_material(name: str = "Eye_Realistic") -> bpy.types.Material:
    """Create procedural dark espresso iris + pupil shader aligned to eye UV center."""
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.08
    bsdf.inputs["Coat Weight"].default_value = 0.9
    bsdf.inputs["Coat Roughness"].default_value = 0.04

    tex = nt.nodes.new("ShaderNodeTexCoord")
    # Generated coords in [0..1]: front pole is min Y (~0.0) in Blender (-Y forward)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex.outputs["Generated"], sep.inputs["Vector"])

    # Darken anterior cornea pole (Generated Y < 0.16) into iris & pupil rings
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.055
    ramp.color_ramp.elements[0].color = (0.02, 0.015, 0.015, 1.0)
    ramp.color_ramp.elements[1].position = 0.145
    ramp.color_ramp.elements[1].color = (0.87, 0.85, 0.82, 1.0)
    el_iris = ramp.color_ramp.elements.new(0.11)
    el_iris.color = (0.14, 0.075, 0.04, 1.0)

    nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _build_practice_leotard(
    verts_bl: np.ndarray,
    uvs: list[tuple[float, float]],
    faces: list[list[tuple[int, int | None]]],
    tights_face_ids: list[int],
    landmarks: dict[str, list[float]],
    collection: bpy.types.Collection,
    mat_leotard: bpy.types.Material,
) -> bpy.types.Object:
    """Create a sleeveless practice leotard from HM08's `helper-tights` shell (thighs & arms exposed)."""
    leo_obj = _create_submesh_object(
        "Practice_Leotard", verts_bl, uvs, faces, tights_face_ids, collection, mat_leotard, smooth=True
    )
    hip_z = landmarks["joint-pelvis"][2]
    clav_z = 0.5 * (landmarks["joint-l-clavicle"][2] + landmarks["joint-r-clavicle"][2])
    sh_x = abs(landmarks["joint-l-shoulder"][0]) + 0.015
    thigh_cutoff_z = hip_z - 0.135  # Stops at upper-mid thigh leaving knees completely bare
    neck_cutoff_z = clav_z + 0.025

    bm = bmesh.new()
    bm.from_mesh(leo_obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    del_faces = []
    for f in bm.faces:
        cen = f.calc_center_median()
        if (
            cen.z < thigh_cutoff_z
            or abs(cen.x) > 0.21
            or (abs(cen.x) > sh_x and cen.z > hip_z + 0.15)
            or cen.z > neck_cutoff_z
        ):
            del_faces.append(f)
    bmesh.ops.delete(bm, geom=del_faces, context="FACES")

    bm.verts.ensure_lookup_table()
    loose_v = [v for v in bm.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")

    # Gently smooth cut borders (leg hem, armhole sleeves, neckline)
    bm.edges.ensure_lookup_table()
    border_verts = [v for v in bm.verts if any(e.is_boundary for e in v.link_edges)]
    if border_verts:
        bmesh.ops.smooth_vert(bm, verts=border_verts, factor=0.45, use_axis_x=True, use_axis_y=True, use_axis_z=True)

    bm.normal_update()
    for v in bm.verts:
        v.co += v.normal * 0.0018

    bm.to_mesh(leo_obj.data)
    bm.free()
    for poly in leo_obj.data.polygons:
        poly.use_smooth = True
    leo_obj.data.update()

    mod_sub = leo_obj.modifiers.new("Smooth_Edge", "SUBSURF")
    mod_sub.levels = 1
    mod_sub.render_levels = 1
    mod_sol = leo_obj.modifiers.new("Fabric_Thickness", "SOLIDIFY")
    mod_sol.thickness = 0.0016
    mod_sol.offset = 1.0
    return leo_obj


def _measure_mesh_stats(obj: bpy.types.Object, is_symmetric_axis: bool = True) -> dict[str, Any]:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    tris = sum(1 for f in bm.faces if len(f.verts) == 3)
    ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    boundary_edges = sum(1 for e in bm.edges if e.is_boundary)
    loose_verts = sum(1 for v in bm.verts if not v.link_edges)

    coords = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)
    sym_err = 0.0
    if is_symmetric_axis and len(coords) > 0:
        sample = coords[::max(1, len(coords) // 1500)]
        diffs = []
        for p in sample:
            mir = np.array([-p[0], p[1], p[2]])
            diffs.append(float(np.min(np.linalg.norm(coords - mir, axis=1))))
        sym_err = max(diffs)

    bm.free()
    return {
        "name": obj.name,
        "vertices": len(obj.data.vertices),
        "edges": len(obj.data.edges),
        "faces": len(obj.data.polygons),
        "triangles_triangulated": quads * 2 + tris + ngons * 3,
        "quads": quads,
        "tris": tris,
        "ngons": ngons,
        "quad_ratio": round(quads / max(len(obj.data.polygons), 1), 4),
        "non_manifold_edges": non_manifold,
        "boundary_edges": boundary_edges,
        "loose_verts": loose_verts,
        "uv_layers": [u.name for u in obj.data.uv_layers],
        "symmetry_max_err_mm": round(sym_err * 1000.0, 3) if is_symmetric_axis else None,
        "bbox_min_m": [round(float(x), 4) for x in coords.min(axis=0)] if len(coords) else None,
        "bbox_max_m": [round(float(x), 4) for x in coords.max(axis=0)] if len(coords) else None,
    }


def _setup_lighting_and_floor(collection: bpy.types.Collection) -> None:
    """Create clean studio cyclorama floor + 3-point lighting using Cycles GPU (OPTIX) or fallback."""
    scene = bpy.context.scene
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Base Contrast"
    if scene.world is None:
        scene.world = bpy.data.worlds.new("StudioWorld")
    if scene.world.node_tree is None:
        scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.045, 0.042, 0.048, 1.0)
        bg.inputs[1].default_value = 0.7

    # Stage floor disc at Z = 0
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=1.35, depth=0.02, location=(0.0, 0.0, -0.01))
    floor = bpy.context.active_object
    floor.name = "Stage_Floor"
    floor.data.materials.append(_make_material("Floor_Matte", (0.14, 0.13, 0.15, 1.0), 0.78))

    def add_area(name: str, loc: tuple[float, float, float], rot_deg: tuple[float, float, float], energy: float, size: float, color: tuple[float, float, float]) -> None:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        collection.objects.link(lobj)
        lobj.location = loc
        lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)

    add_area("Key_Light", (2.1, -2.4, 2.2), (58.0, 0.0, 42.0), 190.0, 1.6, (1.0, 0.96, 0.91))
    add_area("Fill_Light", (-2.2, -1.9, 1.35), (72.0, 0.0, -48.0), 85.0, 2.2, (0.88, 0.93, 1.0))
    add_area("Rim_Light", (-0.9, 2.3, 2.25), (-58.0, 0.0, -158.0), 150.0, 1.4, (1.0, 0.92, 0.80))


def _configure_render_engine(samples: int = 36) -> str:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons.get("cycles")
    device_used = "CPU"
    if prefs:
        cp = prefs.preferences
        optix = cp.get_devices_for_type("OPTIX")
        if optix:
            cp.compute_device_type = "OPTIX"
            for d in optix:
                d.use = True
            scene.cycles.device = "GPU"
            device_used = "OPTIX_GPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1000
    scene.render.resolution_y = 1280
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    return device_used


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


def _create_preliminary_deform_test_scene(
    body_obj: bpy.types.Object,
    leo_obj: bpy.types.Object,
    head_children: list[bpy.types.Object],
    landmarks: dict[str, list[float]],
    collection: bpy.types.Collection,
) -> dict[str, Any]:
    """Create an isolated preliminary FK deformation test scene (NO final Rigify rig!).

    Tests raw HM08 quad edge flow at extreme poses:
      Frame 1: Neutral symmetrical A-pose
      Frame 2: Deep Araimandi (42 deg turnout + ~95 deg knee flexion + dorsiflexed ankle)
      Frame 3: Upper-body shoulder elevation + elbow bend + forearm pronation + finger curl
      Frame 4: Kudithu Mettu heel-raise + metatarsal toe counter-flexion
    """
    lm = {k: Vector(v) for k, v in landmarks.items()}

    # Build temporary minimal diagnostic FK skeleton at exact anatomical landmarks
    arm_data = bpy.data.armatures.new("DIAG_FK_TEST_ARMATURE")
    arm_obj = bpy.data.objects.new("DIAG_FK_TEST_ARMATURE", arm_data)
    collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    def add_bone(
        bname: str,
        head: Vector,
        tail: Vector,
        parent_name: str | None = None,
        connected: bool = False,
        roll_z_hint: Vector = Vector((0.0, -1.0, 0.0)),
    ) -> None:
        eb = arm_data.edit_bones.new(bname)
        eb.head = head
        if (tail - head).length < 0.008:
            tail = head + Vector((0.0, 0.0, 0.02))
        eb.tail = tail
        eb.align_roll(roll_z_hint)
        if parent_name:
            eb.parent = arm_data.edit_bones[parent_name]
            eb.use_connect = connected

    pelvis = lm["joint-pelvis"]
    sp1 = lm["joint-spine-1"]
    sp2 = lm["joint-spine-2"]
    sp3 = lm["joint-spine-3"]
    neck = lm["joint-neck"]
    head = lm["joint-head"]
    head_top = head + Vector((0.0, 0.0, 0.14))

    add_bone("hips", pelvis, sp1)
    add_bone("spine_01", sp1, sp2, "hips", True)
    add_bone("spine_02", sp2, sp3, "spine_01", True)
    add_bone("chest", sp3, neck, "spine_02", True)
    add_bone("neck", neck, head, "chest", True)
    add_bone("head", head, head_top, "neck", True)

    for s in ("l", "r"):
        clav = lm[f"joint-{s}-clavicle"]
        sh = lm[f"joint-{s}-shoulder"]
        el = lm[f"joint-{s}-elbow"]
        wr = lm[f"joint-{s}-hand"]
        h3 = lm[f"joint-{s}-hand-3"]
        add_bone(f"clavicle.{s.upper()}", clav, sh, "chest")
        add_bone(f"upper_arm.{s.upper()}", sh, el, f"clavicle.{s.upper()}", True)
        add_bone(f"forearm.{s.upper()}", el, wr, f"upper_arm.{s.upper()}", True)
        add_bone(f"hand.{s.upper()}", wr, h3, f"forearm.{s.upper()}", True)
        for fi in range(1, 6):
            max_seg = 4
            f_pts = [lm[f"joint-{s}-finger-{fi}-{k}"] for k in range(1, max_seg + 1)]
            add_bone(f"f{fi}_1.{s.upper()}", f_pts[0], f_pts[1], f"hand.{s.upper()}")
            add_bone(f"f{fi}_2.{s.upper()}", f_pts[1], f_pts[2], f"f{fi}_1.{s.upper()}", True)
            add_bone(f"f{fi}_3.{s.upper()}", f_pts[2], f_pts[3], f"f{fi}_2.{s.upper()}", True)

        hip = lm[f"joint-{s}-upper-leg"]
        knee = lm[f"joint-{s}-knee"]
        ank = lm[f"joint-{s}-ankle"]
        f2 = lm[f"joint-{s}-foot-2"]
        toe_tip = Vector((f2.x, f2.y - 0.055, max(0.012, f2.z - 0.01)))
        add_bone(f"thigh.{s.upper()}", hip, knee, "hips", False, Vector((0.0, -1.0, 0.0)))
        add_bone(f"shin.{s.upper()}", knee, ank, f"thigh.{s.upper()}", True, Vector((0.0, -1.0, 0.0)))
        add_bone(f"foot.{s.upper()}", ank, f2, f"shin.{s.upper()}", True, Vector((0.0, 0.0, 1.0)))
        add_bone(f"toe.{s.upper()}", f2, toe_tip, f"foot.{s.upper()}", True, Vector((0.0, 0.0, 1.0)))

    bpy.ops.object.mode_set(mode="OBJECT")

    # Bind body + leotard with Blender Automatic Weights for raw topology diagnostic stress test
    bpy.ops.object.select_all(action="DESELECT")
    body_obj.select_set(True)
    leo_obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    for child_obj in head_children:
        child_obj.parent = arm_obj
        vg = child_obj.vertex_groups.new(name="head")
        vg.add(list(range(len(child_obj.data.vertices))), 1.0, "REPLACE")
        mod = child_obj.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = arm_obj

    # Exact vector-aiming helper for world-space diagnostic poses (zero Euler sign guessing)
    def aim_bone_world(bone_name: str, target_dir_world: Vector, twist_deg: float = 0.0) -> None:
        pb_one = arm_obj.pose.bones[bone_name]
        pb_one.rotation_mode = "QUATERNION"
        rest_world_mat = arm_obj.data.bones[bone_name].matrix_local.to_3x3()
        rest_y_world = (rest_world_mat @ Vector((0.0, 1.0, 0.0))).normalized()
        tgt = target_dir_world.normalized()
        delta_world = rest_y_world.rotation_difference(tgt)
        if abs(twist_deg) > 1e-4:
            delta_world = Quaternion(tgt, math.radians(twist_deg)) @ delta_world
        desired_world_mat = delta_world.to_matrix() @ rest_world_mat

        # Convert world orientation into bone-local delta rotation relative to current parent pose
        bpy.context.view_layer.update()
        if pb_one.parent:
            parent_pose_mat = pb_one.parent.matrix.to_3x3()
            parent_rest_mat = pb_one.parent.bone.matrix_local.to_3x3()
            local_rest = parent_rest_mat.inverted() @ rest_world_mat
            local_rot = (parent_pose_mat @ local_rest).inverted() @ desired_world_mat
        else:
            local_rot = rest_world_mat.inverted() @ desired_world_mat
        pb_one.rotation_quaternion = local_rot.to_quaternion()

    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 4

    def reset_pose() -> None:
        for pb in arm_obj.pose.bones:
            pb.rotation_mode = "QUATERNION"
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))

    def key_all(frame: int) -> None:
        for pb in arm_obj.pose.bones:
            pb.keyframe_insert(data_path="location", frame=frame)
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    # Frame 1: Rest A-pose
    reset_pose()
    key_all(1)

    # Frame 2: Deep Araimandi (outward thigh turnout + ~90 deg knee flexion + flat turned-out feet + Natyarambhe arms)
    reset_pose()
    arm_obj.pose.bones["hips"].location = Vector((0.0, -0.14, 0.0))
    aim_bone_world("thigh.L", Vector((0.50, -0.55, -0.66)), twist_deg=-35.0)
    aim_bone_world("thigh.R", Vector((-0.50, -0.55, -0.66)), twist_deg=35.0)
    aim_bone_world("shin.L", Vector((0.12, 0.08, -0.99)), twist_deg=-35.0)
    aim_bone_world("shin.R", Vector((-0.12, 0.08, -0.99)), twist_deg=35.0)
    aim_bone_world("foot.L", Vector((0.64, -0.76, -0.04)))
    aim_bone_world("foot.R", Vector((-0.64, -0.76, -0.04)))
    aim_bone_world("upper_arm.L", Vector((0.94, -0.22, -0.10)))
    aim_bone_world("upper_arm.R", Vector((-0.94, -0.22, -0.10)))
    aim_bone_world("forearm.L", Vector((0.92, -0.35, 0.05)))
    aim_bone_world("forearm.R", Vector((-0.92, -0.35, 0.05)))
    key_all(2)

    # Frame 3: Elevated Shoulder + 90 deg Elbow Flexion + 85 deg Forearm Pronation Twist + Finger Curl
    reset_pose()
    aim_bone_world("clavicle.L", Vector((0.92, 0.0, 0.35)))
    aim_bone_world("clavicle.R", Vector((-0.92, 0.0, 0.35)))
    aim_bone_world("upper_arm.L", Vector((0.88, -0.22, 0.42)))
    aim_bone_world("upper_arm.R", Vector((-0.88, -0.22, 0.42)))
    aim_bone_world("forearm.L", Vector((-0.15, -0.62, 0.77)), twist_deg=85.0)
    aim_bone_world("forearm.R", Vector((0.15, -0.62, 0.77)), twist_deg=-85.0)
    for s in ("L", "R"):
        for fi in range(2, 6):
            for seg in range(1, 4):
                pb_f = arm_obj.pose.bones[f"f{fi}_{seg}.{s}"]
                pb_f.rotation_quaternion = Euler((math.radians(52.0), 0.0, 0.0), "XYZ").to_quaternion()
        arm_obj.pose.bones[f"f1_2.{s}"].rotation_quaternion = Euler((math.radians(34.0), 0.0, 0.0), "XYZ").to_quaternion()
    key_all(3)

    # Frame 4: Kudithu Mettu Heel-Raise & Metatarsal Toe Counter-Flexion
    reset_pose()
    arm_obj.pose.bones["hips"].location = Vector((0.0, 0.058, 0.0))
    aim_bone_world("foot.L", Vector((0.10, -0.78, -0.61)))
    aim_bone_world("foot.R", Vector((-0.10, -0.78, -0.61)))
    aim_bone_world("toe.L", Vector((0.10, -0.99, 0.0)))
    aim_bone_world("toe.R", Vector((-0.10, -0.99, 0.0)))
    key_all(4)

    # Evaluate edge-stretch & volume diagnostics on evaluated deformed mesh per frame
    depsgraph = bpy.context.evaluated_depsgraph_get()
    scene.frame_set(1)
    depsgraph.update()
    rest_eval = body_obj.evaluated_get(depsgraph).to_mesh()
    rest_edges = np.array(
        [(rest_eval.vertices[e.vertices[0]].co - rest_eval.vertices[e.vertices[1]].co).length for e in rest_eval.edges],
        dtype=np.float64,
    )
    rest_edges = np.maximum(rest_edges, 1e-6)
    body_obj.evaluated_get(depsgraph).to_mesh_clear()

    pose_stretch: dict[str, Any] = {}
    for fname, label in [(2, "araimandi_knees_hips"), (3, "arms_twist_fingers"), (4, "heel_raise_toes")]:
        scene.frame_set(fname)
        depsgraph.update()
        cur_eval = body_obj.evaluated_get(depsgraph).to_mesh()
        cur_edges = np.array(
            [(cur_eval.vertices[e.vertices[0]].co - cur_eval.vertices[e.vertices[1]].co).length for e in cur_eval.edges],
            dtype=np.float64,
        )
        ratios = cur_edges / rest_edges
        min_z = float(min(v.co.z for v in cur_eval.vertices))
        body_obj.evaluated_get(depsgraph).to_mesh_clear()
        pose_stretch[label] = {
            "max_edge_stretch_ratio": round(float(ratios.max()), 3),
            "min_edge_compression_ratio": round(float(ratios.min()), 3),
            "edges_gt_1_8x": int(np.sum(ratios > 1.8)),
            "edges_lt_0_4x": int(np.sum(ratios < 0.4)),
            "min_vertex_z_m": round(min_z, 4),
        }

    # Save deformation test .blend & render stress frames
    scene.frame_set(2)
    bpy.ops.wm.save_as_mainfile(filepath=str(DEFORM_BLEND))
    _render_view("Cam_Deform_Araimandi", (0.0, -3.55, 0.72), (0.0, 0.0, 0.65), 72.0, RENDER_DIR / "phase1_deform_araimandi.png")
    scene.frame_set(3)
    _render_view("Cam_Deform_Upper", (0.28, -2.25, 1.24), (0.0, 0.0, 1.18), 72.0, RENDER_DIR / "phase1_deform_upper.png")
    scene.frame_set(4)
    _render_view("Cam_Deform_FootToe", (0.78, -0.78, 0.16), (0.0, 0.0, 0.13), 70.0, RENDER_DIR / "phase1_deform_feet.png")

    return pose_stretch


def main() -> None:
    _ensure_d_drive_temp()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    RENDER_DIR.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("Experimental_Dancer_v2")
    bpy.context.scene.collection.children.link(col)

    vg_map = json.loads((ASSET_DIR / "basemesh_vertex_groups.json").read_text(encoding="utf-8"))
    raw_verts, uvs, faces, _ = _parse_obj(ASSET_DIR / "base.obj")
    shaped_verts = _apply_targets(raw_verts)

    body_idxs = sorted(_expand_groups(vg_map, ("body",)))
    body_sym_err_dm = _symmetrize_subrange(shaped_verts, body_idxs)
    for k in ("helper-upper-teeth", "helper-lower-teeth", "helper-tongue"):
        _symmetrize_subrange(shaped_verts, sorted(_expand_groups(vg_map, (k,))))

    # Mirror L->R eye vertex sets explicitly so eyeballs sit identically in sockets
    eye_l_idxs = sorted(_expand_groups(vg_map, ("helper-l-eye",)))
    eye_r_idxs = sorted(_expand_groups(vg_map, ("helper-r-eye",)))
    if len(eye_l_idxs) == len(eye_r_idxs):
        eye_all = eye_l_idxs + eye_r_idxs
        _symmetrize_subrange(shaped_verts, eye_all)

    # Mirror every joint-* pair across X=0 before conversion
    joint_keys = sorted(k for k in vg_map if k.startswith("joint-"))
    for jk in joint_keys:
        if jk.startswith("joint-l-"):
            rk = jk.replace("joint-l-", "joint-r-", 1)
            if rk in vg_map:
                li = sorted(_expand_groups(vg_map, (jk,)))
                ri = sorted(_expand_groups(vg_map, (rk,)))
                for a, b in zip(li, ri):
                    avg_x = 0.5 * (abs(shaped_verts[a, 0]) + abs(shaped_verts[b, 0]))
                    avg_y = 0.5 * (shaped_verts[a, 1] + shaped_verts[b, 1])
                    avg_z = 0.5 * (shaped_verts[a, 2] + shaped_verts[b, 2])
                    shaped_verts[a] = [avg_x, avg_y, avg_z]
                    shaped_verts[b] = [-avg_x, avg_y, avg_z]

    verts_bl, scale_factor = _obj_to_blender_coords(shaped_verts, body_idxs)

    # Extract exact Blender-space joint centers
    landmarks: dict[str, list[float]] = {}
    for jk in joint_keys:
        idxs = sorted(_expand_groups(vg_map, (jk,)))
        center = verts_bl[idxs].mean(axis=0)
        landmarks[jk] = [round(float(x), 5) for x in center]
    LANDMARKS_JSON.write_text(json.dumps(landmarks, indent=2), encoding="utf-8")

    # Separate clean visible anatomy meshes
    mat_skin = _make_material("Skin_Neutral", (0.64, 0.45, 0.34, 1.0), 0.55)
    mat_eye = _make_eye_material("Eye_Realistic")
    mat_mouth = _make_material("Mouth_Teeth_Tongue", (0.72, 0.64, 0.60, 1.0), 0.35)
    mat_leotard = _make_material("Practice_Leotard_Charcoal", (0.14, 0.11, 0.14, 1.0), 0.62)

    def faces_for(vset: set[int]) -> list[int]:
        return [idx for idx, f_refs in enumerate(faces) if all(v in vset for v, _ in f_refs)]

    body_obj = _create_submesh_object("HumanBody_Base", verts_bl, uvs, faces, faces_for(_expand_groups(vg_map, ("body",))), col, mat_skin)
    eye_l_obj = _create_submesh_object("Eye_L", verts_bl, uvs, faces, faces_for(_expand_groups(vg_map, ("helper-l-eye",))), col, mat_eye)
    eye_r_obj = _create_submesh_object("Eye_R", verts_bl, uvs, faces, faces_for(_expand_groups(vg_map, ("helper-r-eye",))), col, mat_eye)
    uteeth_obj = _create_submesh_object("UpperTeeth", verts_bl, uvs, faces, faces_for(_expand_groups(vg_map, ("helper-upper-teeth",))), col, mat_mouth)
    lteeth_obj = _create_submesh_object("LowerTeeth", verts_bl, uvs, faces, faces_for(_expand_groups(vg_map, ("helper-lower-teeth",))), col, mat_mouth)
    tongue_obj = _create_submesh_object("Tongue", verts_bl, uvs, faces, faces_for(_expand_groups(vg_map, ("helper-tongue",))), col, mat_mouth)

    leo_obj = _build_practice_leotard(
        verts_bl, uvs, faces, faces_for(_expand_groups(vg_map, ("helper-tights",))), landmarks, col, mat_leotard
    )

    _setup_lighting_and_floor(col)
    render_device = _configure_render_engine(samples=36)

    # Save clean unrigged Phase 1 neutral A-pose file FIRST
    bpy.ops.wm.save_as_mainfile(filepath=str(APOSE_BLEND))

    # Render full-body Front, Side, Three-Quarter (3.95m distance so crown to floor fits cleanly)
    _render_view("Cam_Front", (0.0, -3.95, 0.84), (0.0, 0.0, 0.82), 75.0, RENDER_DIR / "phase1_apose_front.png")
    _render_view("Cam_Side", (3.95, 0.0, 0.84), (0.0, 0.0, 0.82), 75.0, RENDER_DIR / "phase1_apose_side.png")
    _render_view("Cam_ThreeQuarter", (2.45, -3.15, 0.94), (0.0, 0.0, 0.82), 75.0, RENDER_DIR / "phase1_apose_threequarter.png")

    # Anthropometric & topology audit on unrigged clean A-pose
    sh_l = Vector(landmarks["joint-l-shoulder"])
    el_l = Vector(landmarks["joint-l-elbow"])
    wr_l = Vector(landmarks["joint-l-hand"])
    hip_l = Vector(landmarks["joint-l-upper-leg"])
    kn_l = Vector(landmarks["joint-l-knee"])
    an_l = Vector(landmarks["joint-l-ankle"])
    head_c = Vector(landmarks["joint-head"])
    chin_y_approx = head_c.z - 0.11

    body_stats = _measure_mesh_stats(body_obj, is_symmetric_axis=True)
    leo_stats = _measure_mesh_stats(leo_obj, is_symmetric_axis=True)
    parts_stats = [_measure_mesh_stats(o, is_symmetric_axis=False) for o in (eye_l_obj, eye_r_obj, uteeth_obj, lteeth_obj, tongue_obj)]

    # Compute A-pose arm downward angle relative to horizontal shoulder axis
    arm_vec = wr_l - sh_l
    arm_down_deg = math.degrees(math.atan2(-arm_vec.z, abs(arm_vec.x)))

    anthropometry = {
        "standing_height_m": round(body_stats["bbox_max_m"][2] - body_stats["bbox_min_m"][2], 4),
        "floor_min_z_m": body_stats["bbox_min_m"][2],
        "shoulder_width_m": round(2.0 * sh_l.x, 4),
        "hip_joint_width_m": round(2.0 * hip_l.x, 4),
        "upper_arm_len_m": round((el_l - sh_l).length, 4),
        "forearm_len_m": round((wr_l - el_l).length, 4),
        "thigh_len_m": round((kn_l - hip_l).length, 4),
        "shin_len_m": round((an_l - kn_l).length, 4),
        "head_height_est_m": round(body_stats["bbox_max_m"][2] - chin_y_approx, 4),
        "a_pose_arm_angle_below_horizontal_deg": round(arm_down_deg, 2),
        "macro_scale_factor_dm_to_m": round(scale_factor, 6),
        "raw_symmetrized_body_err_mm": round(body_sym_err_dm * scale_factor * 1000.0, 4),
    }

    # Create separate preliminary deformation test scene (temporary FK diagnostic armature)
    deform_metrics = _create_preliminary_deform_test_scene(
        body_obj,
        leo_obj,
        [eye_l_obj, eye_r_obj, uteeth_obj, lteeth_obj, tongue_obj],
        landmarks,
        col,
    )

    audit = {
        "render_device": render_device,
        "apose_blend": str(APOSE_BLEND),
        "deform_test_blend": str(DEFORM_BLEND),
        "anthropometry": anthropometry,
        "body_mesh": body_stats,
        "leotard_mesh": leo_stats,
        "accessory_meshes": parts_stats,
        "preliminary_deformation_diagnostics": deform_metrics,
    }
    METRICS_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("PHASE1_COMPLETE:", json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
