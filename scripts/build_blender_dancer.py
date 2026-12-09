"""Straighten, open eyelids, dress, rig (62 bones + 52 ARKit shape keys), and export
the ZBrush Bharatanatyam sculpt (4_Sculpt_19022025.fbx) inside Blender 5.3.0.

Outputs:
  - Editable Blender project: data/blender/bharatanatyam_dancer_apose.blend
  - Production Studio GLB:    frontend/assets/nritya_human_dancer.glb
"""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FBX = ROOT / "data" / "imported_models" / "bharathanatyam-dancer" / "source" / "4_Sculpt_19022025.fbx"
DEFAULT_BLEND = ROOT / "data" / "blender" / "bharatanatyam_dancer_apose.blend"
DEFAULT_GLB = ROOT / "frontend" / "assets" / "nritya_human_dancer.glb"
PREVIEW_DIR = ROOT / "data" / "tmp" / "fbx_inspect"

# Exact 52 Apple ARKit Blendshape names expected by dancer3d.js & extractor.py
ARKIT_52_NAMES: tuple[str, ...] = (
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight", "tongueOut",
)
ARKIT_INDEX = {n: i for i, n in enumerate(ARKIT_52_NAMES)}


def _gltf_to_blender(pt: tuple[float, float, float]) -> Vector:
    return Vector((pt[0], -pt[2], pt[1]))


def _build_bone_table() -> list[tuple[str, str | None, tuple[float, float, float]]]:
    """Exact 62-bone A-pose skeleton aligned to straightened ZBrush sculpt & dancer3d.js."""
    bones: list[tuple[str, str | None, tuple[float, float, float]]] = [
        ("hips", None, (0.0, 0.865, 0.0)),
        ("spine", "hips", (0.0, 1.005, 0.002)),
        ("chest", "spine", (0.0, 1.175, 0.005)),
        ("neck", "chest", (0.0, 1.320, 0.0)),
        ("head", "neck", (0.0, 1.400, 0.004)),
        ("eye_L", "head", (0.0328, 1.488, 0.0735)),
        ("eye_R", "head", (-0.0328, 1.488, 0.0735)),
        ("braid", "head", (0.0, 1.395, -0.074)),
        ("braid_1", "braid", (0.0, 1.295, -0.080)),
        ("braid_2", "braid_1", (0.0, 1.150, -0.084)),
        ("braid_3", "braid_2", (0.0, 1.005, -0.088)),
        ("jhumka_L", "head", (0.078, 1.456, 0.002)),
        ("jhumka_R", "head", (-0.078, 1.456, 0.002)),
        ("shoulder_L", "chest", (0.062, 1.235, 0.0)),
        ("upperArm_L", "shoulder_L", (0.162, 1.170, -0.010)),
        ("forearm_L", "upperArm_L", (0.332, 1.022, -0.005)),
        ("hand_L", "forearm_L", (0.502, 0.874, 0.000)),
        ("shoulder_R", "chest", (-0.062, 1.235, 0.0)),
        ("upperArm_R", "shoulder_R", (-0.162, 1.170, -0.010)),
        ("forearm_R", "upperArm_R", (-0.332, 1.022, -0.005)),
        ("hand_R", "forearm_R", (-0.502, 0.874, 0.000)),
        ("thigh_L", "hips", (0.095, 0.835, 0.0)),
        ("shin_L", "thigh_L", (0.095, 0.455, 0.005)),
        ("foot_L", "shin_L", (0.095, 0.075, -0.010)),
        ("toe_L", "foot_L", (0.095, 0.018, 0.068)),
        ("thigh_R", "hips", (-0.095, 0.835, 0.0)),
        ("shin_R", "thigh_R", (-0.095, 0.455, 0.005)),
        ("foot_R", "shin_R", (-0.095, 0.075, -0.010)),
        ("toe_R", "foot_R", (-0.095, 0.018, 0.068)),
        ("visiri_L", "hips", (0.095, 0.540, 0.132)),
        ("visiri_C", "hips", (0.0, 0.540, 0.144)),
        ("visiri_R", "hips", (-0.095, 0.540, 0.132)),
    ]
    for side_tag, sx in (("L", 1.0), ("R", -1.0)):
        parent_hand = f"hand_{side_tag}"
        wrist = np.array([sx * 0.500, 0.949, 0.010], dtype=float)
        elbow = np.array([sx * 0.330, 1.097, 0.005], dtype=float)
        fwd = wrist - elbow
        fwd /= np.linalg.norm(fwd)
        palm_norm = np.array([0.0, 0.0, 1.0], dtype=float)
        lat = np.cross(palm_norm, fwd)
        lat /= np.linalg.norm(lat)
        if sx < 0:
            lat = -lat
        specs = [
            ("thumb", 0.026, 0.022, [0.024, 0.020, 0.018], 0.42),
            ("index", 0.068, 0.016, [0.026, 0.019, 0.015], 0.06),
            ("middle", 0.072, 0.005, [0.029, 0.021, 0.016], 0.00),
            ("ring", 0.069, -0.007, [0.026, 0.019, 0.015], -0.05),
            ("pinky", 0.064, -0.019, [0.021, 0.016, 0.013], -0.12),
        ]
        for fname, base_f, base_l, seg_lens, splay in specs:
            pass
        wrist = np.array([sx * 0.502, 0.874, 0.000], dtype=float)
        elbow = np.array([sx * 0.332, 1.022, -0.005], dtype=float)
        fwd = wrist - elbow
        fwd /= np.linalg.norm(fwd)
        palm_norm = np.array([0.0, 0.0, 1.0], dtype=float)
        lat = np.cross(palm_norm, fwd)
        lat /= np.linalg.norm(lat)
        if sx < 0:
            lat = -lat
        for fname, base_f, base_l, seg_lens, splay in specs:
            fdir = fwd * math.cos(splay) + lat * math.sin(splay)
            fdir /= np.linalg.norm(fdir)
            cur = wrist + fwd * base_f + lat * base_l + palm_norm * (0.004 if fname == "thumb" else 0.0)
            prev_bone = parent_hand
            for j, slen in enumerate(seg_lens, start=1):
                bname = f"{fname}{j}_{side_tag}"
                bones.append((bname, prev_bone, (round(float(cur[0]), 5), round(float(cur[1]), 5), round(float(cur[2]), 5))))
                cur = cur + fdir * slen
                prev_bone = bname
    return bones


GLTF_BONES = _build_bone_table()
BONE_POS_BLENDER = {name: _gltf_to_blender(pos) for name, _, pos in GLTF_BONES}


# ---------------------------------------------------------------------------
# Procedural High-Detail Textures via Native Blender Pixels (No PIL needed!)
# ---------------------------------------------------------------------------
def _make_blender_image(name: str, rgb_or_rgba: np.ndarray) -> bpy.types.Image:
    h, w, c = rgb_or_rgba.shape
    if c == 3:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :3] = np.clip(rgb_or_rgba, 0.0, 1.0)
    else:
        rgba = np.clip(rgb_or_rgba, 0.0, 1.0).astype(np.float32)
    # Blender image buffer row-0 is bottom of image
    rgba_bl = np.flipud(rgba)
    img = bpy.data.images.new(name, width=w, height=h, alpha=(c == 4))
    img.colorspace_settings.name = "sRGB"
    img.pixels.foreach_set(rgba_bl.ravel().tolist())
    img.pack()
    return img


def make_zbrush_face_skin_image(
    eye_x: float,
    eye_z: float,
    mouth_z: float,
    bindi_z: float,
    brow_z: float,
    w: int = 1024,
    h: int = 1024,
) -> bpy.types.Image:
    """Warm honey-peach Indian skin + aligned Bharatanatyam kohl, brows, bindi, and rose lips."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array([0.85, 0.64, 0.49], dtype=np.float32)  # rich warm honey skin

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = yy / h
    theta = (u - 0.5) * (2.0 * math.pi)
    # Map v in [0..1] linearly across z in [1.25 .. 1.62]
    z = 1.62 - v * 0.37

    # Soft cheek rose blush + forehead/nose bridge radiance
    forehead_hi = np.exp(-(theta / 0.32) ** 2) * np.exp(-((z - (bindi_z + 0.015)) / 0.025) ** 2) * 0.06
    nose_hi = np.exp(-(theta / 0.065) ** 2) * np.exp(-((z - 1.460) / 0.025) ** 2) * 0.07
    arr *= (1.0 + forehead_hi[:, :, None] + nose_hi[:, :, None])

    for sx in (-1.0, 1.0):
        d_cheek = ((theta - sx * 0.42) / 0.20) ** 2 + ((z - 1.455) / 0.024) ** 2
        blush = np.exp(-d_cheek * 1.3) * 0.24
        arr[:, :, 0] = arr[:, :, 0] * (1 - blush) + 0.86 * blush
        arr[:, :, 1] = arr[:, :, 1] * (1 - blush) + 0.43 * blush
        arr[:, :, 2] = arr[:, :, 2] * (1 - blush) + 0.37 * blush

    # Eyebrows calibrated snugly along ZBrush supraorbital brow ridge
    eye_theta = math.atan2(eye_x, 0.072)
    for sx in (-1.0, 1.0):
        t_rel = (theta * sx - eye_theta * 0.94) / 0.19
        by = brow_z + 0.0048 * (1.0 - t_rel ** 2) - 0.0020 * np.maximum(0.0, t_rel)
        brow_m = np.exp(-((z - by) / 0.0020) ** 2) * np.exp(-np.maximum(0.0, np.abs(t_rel) - 0.85) ** 2 / 0.04)
        brow_m = np.clip(brow_m * 0.88, 0.0, 1.0)
        arr = arr * (1.0 - brow_m[:, :, None]) + np.array([0.07, 0.045, 0.05]) * brow_m[:, :, None]

    # Sharp kohl eyeliner (Kaajal) wrapping opened ZBrush upper/lower lids
    for sx in (-1.0, 1.0):
        et = (theta * sx - eye_theta) / 0.20
        ez = z - eye_z
        up_curve = 0.0076 * np.sqrt(np.clip(1.0 - et ** 2, 0.0, 1.0)) + 0.0020 * np.maximum(0.0, et - 0.65)
        lo_curve = -0.0052 * np.sqrt(np.clip(1.0 - et ** 2, 0.0, 1.0))
        up_m = np.exp(-((ez - up_curve) / 0.0017) ** 2) * np.exp(-np.maximum(0.0, np.abs(et) - 1.08) ** 2 / 0.03)
        lo_m = np.exp(-((ez - lo_curve) / 0.0013) ** 2) * np.exp(-np.maximum(0.0, np.abs(et) - 0.94) ** 2 / 0.03)
        kohl = np.clip(np.maximum(up_m * 0.95, lo_m * 0.82), 0.0, 1.0)
        arr = arr * (1.0 - kohl[:, :, None]) + np.array([0.04, 0.028, 0.035]) * kohl[:, :, None]

    # Subtle natural rose lip blush hugging ONLY the real ZBrush vermilion (lip parting ~ mouth_z)
    lt = theta / 0.25
    in_mx = np.exp(-np.maximum(0.0, np.abs(lt) - 0.62) ** 2 / 0.08)
    smile_lift = 0.0022 * np.minimum(1.0, lt ** 2)
    arch = np.sqrt(np.clip(1.0 - lt ** 2, 0.0, 1.0))
    upper_y = mouth_z + smile_lift + 0.0055 * arch
    lower_y = mouth_z + smile_lift - 0.0055 * arch
    lip_m = np.clip(np.clip((upper_y - z) / 0.0020, 0.0, 1.0) * np.clip((z - lower_y) / 0.0020, 0.0, 1.0) * in_mx, 0.0, 1.0)
    seam = np.exp(-((z - (mouth_z + smile_lift)) / 0.0009) ** 2) * in_mx * 0.28
    arr = arr * (1.0 - lip_m[:, :, None] * 0.22) + np.array([0.64, 0.19, 0.23]) * (lip_m[:, :, None] * 0.22)
    arr = arr * (1.0 - seam[:, :, None]) + np.array([0.36, 0.10, 0.13]) * seam[:, :, None]

    # Classical Red Kumkum Bindi + gold center dot
    d_bindi = (theta / 0.050) ** 2 + ((z - bindi_z) / 0.0050) ** 2
    b_m = np.clip(np.exp(-d_bindi ** 2 * 1.8), 0.0, 1.0)
    arr = arr * (1.0 - b_m[:, :, None]) + np.array([0.76, 0.05, 0.09]) * b_m[:, :, None]
    d_dot = (theta / 0.015) ** 2 + ((z - bindi_z) / 0.0016) ** 2
    d_m = np.clip(np.exp(-d_dot ** 2 * 2.0), 0.0, 1.0)
    arr = arr * (1.0 - d_m[:, :, None]) + np.array([0.98, 0.84, 0.45]) * d_m[:, :, None]

    return _make_blender_image("NrityaFaceSkin", arr)


def make_body_alta_skin_image(w: int = 512, h: int = 512) -> bpy.types.Image:
    """Honey-peach limb skin transitioning into crimson Bharatanatyam Alta dye at v > 0.78."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array([0.85, 0.64, 0.49], dtype=np.float32)
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    alta = np.clip((v - 0.78) / 0.14, 0.0, 1.0)
    arr[:, :, 0] = arr[:, :, 0] * (1 - alta * 0.88) + 0.74 * (alta * 0.88)
    arr[:, :, 1] = arr[:, :, 1] * (1 - alta * 0.88) + 0.10 * (alta * 0.88)
    arr[:, :, 2] = arr[:, :, 2] * (1 - alta * 0.88) + 0.13 * (alta * 0.88)
    return _make_blender_image("NrityaBodySkin", arr)


def make_eye_image(w: int = 512, h: int = 512) -> bpy.types.Image:
    """Natural warm sclera + perfectly round rich dark brown iris, limbal ring & corneal glint."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array([0.92, 0.89, 0.87], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    theta_u = (xx / w - 0.5) * (2.0 * math.pi)
    phi_v = (yy / h - 0.5) * math.pi
    ang_r = np.sqrt(theta_u ** 2 + phi_v ** 2)
    iris_r, pupil_r = 0.65, 0.25
    radial_tex = 0.84 + 0.16 * np.sin(np.arctan2(phi_v, theta_u) * 28.0)
    in_iris = ang_r < iris_r
    limbal = np.exp(-((ang_r - iris_r) / 0.04) ** 2)
    arr[in_iris] = np.array([0.19, 0.10, 0.065]) * radial_tex[in_iris, None]
    arr = arr * (1 - limbal[:, :, None] * 0.65) + np.array([0.07, 0.04, 0.04]) * (limbal[:, :, None] * 0.65)
    arr[ang_r < pupil_r] = np.array([0.03, 0.025, 0.03])
    lid_shadow = np.clip((-phi_v - 0.14) / 0.52, 0.0, 0.30)
    arr *= (1.0 - lid_shadow[:, :, None])
    glint = np.exp(-(((theta_u - 0.14) / 0.065) ** 2 + ((phi_v + 0.14) / 0.065) ** 2) * 2.0)
    arr = arr * (1 - glint[:, :, None]) + np.array([1.0, 0.98, 0.94]) * glint[:, :, None]
    return _make_blender_image("NrityaEyeball", arr)


def make_silk_image(w: int = 512, h: int = 512) -> bpy.types.Image:
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array([0.56, 0.055, 0.105], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    weave = 0.93 + 0.07 * np.sin(xx * 1.15) * np.cos(yy * 1.15)
    gold = np.exp(-((np.sin(yy * 0.22)) ** 2) * 20.0) * 0.10
    arr *= weave[:, :, None]
    arr[:, :, 0] = arr[:, :, 0] * (1 - gold) + 0.84 * gold
    arr[:, :, 1] = arr[:, :, 1] * (1 - gold) + 0.62 * gold
    arr[:, :, 2] = arr[:, :, 2] * (1 - gold) + 0.22 * gold
    return _make_blender_image("NrityaSilkCrimson", arr)


def make_zari_image(w: int = 512, h: int = 512) -> bpy.types.Image:
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array([0.84, 0.65, 0.21], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    motif = 0.88 + 0.12 * np.sin(xx * 0.25) * np.sin(yy * 0.25)
    stripe = (np.sin(yy * 0.45) > 0.85).astype(np.float32)
    arr *= motif[:, :, None]
    arr = arr * (1 - stripe[:, :, None] * 0.55) + np.array([0.48, 0.06, 0.11]) * (stripe[:, :, None] * 0.55)
    return _make_blender_image("NrityaGoldZari", arr)


def make_eyelash_card_image(w: int = 512, h: int = 256) -> bpy.types.Image:
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.array([0.04, 0.025, 0.03], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = yy / h  # v=0 root -> v=1 lash tip
    freq = 64.0
    strand_phase = (u * freq) % 1.0
    taper = np.clip(1.0 - v * 0.82, 0.12, 1.0)
    in_lash = np.abs(strand_phase - 0.5) < (0.30 * taper)
    root_band = np.exp(-(v / 0.18) ** 2)
    arch = np.sin(np.clip(u, 0.0, 1.0) * math.pi) ** 0.45
    alpha = np.where(in_lash, np.clip((1.0 - v) ** 1.15 * arch + root_band * 0.45, 0.0, 1.0), root_band * 0.35)
    rgba[:, :, 3] = np.clip(alpha, 0.0, 1.0)
    return _make_blender_image("NrityaEyelashCard", rgba)


def _make_height_normal_image(name: str, height_arr: np.ndarray, strength: float = 2.0) -> bpy.types.Image:
    """Convert a scalar [H, W] height field into a packed tangent-space Normal map."""
    h, w = height_arr.shape
    dx = np.roll(height_arr, -1, axis=1) - np.roll(height_arr, 1, axis=1)
    dy = np.roll(height_arr, -1, axis=0) - np.roll(height_arr, 1, axis=0)
    nx = -dx * strength
    ny = dy * strength
    nz = np.ones_like(height_arr)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    rgb = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1).astype(np.float32)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    img = bpy.data.images.new(name, width=w, height=h, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.flipud(rgba).ravel().tolist())
    img.pack()
    return img


def make_skin_normal_image(w: int = 512, h: int = 512) -> bpy.types.Image:
    rng = np.random.default_rng(7)
    pores = rng.normal(0.0, 0.35, size=(h, w)).astype(np.float32)
    return _make_height_normal_image("NrityaSkinNormal", pores, strength=0.14)


def make_silk_normal_image(w: int = 512, h: int = 512) -> bpy.types.Image:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    weave = 0.65 * np.sin(xx * 1.15) * np.cos(yy * 1.15) + 0.35 * np.sin(yy * 0.22)
    return _make_height_normal_image("NrityaSilkNormal", weave, strength=0.55)


def make_zari_normal_image(w: int = 512, h: int = 512) -> bpy.types.Image:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    emboss = 0.55 * np.sin(xx * 0.25) * np.sin(yy * 0.25) + 0.45 * np.cos(yy * 0.45)
    return _make_height_normal_image("NrityaZariNormal", emboss, strength=1.25)


# ---------------------------------------------------------------------------
# Geometry Helpers (Clean Transform, Eyeball, Pleated Dhoti & Visiri)
# ---------------------------------------------------------------------------
def _bake_world_transform(obj: bpy.types.Object) -> None:
    mw = obj.matrix_world.copy()
    obj.data.transform(mw)
    obj.matrix_world = Matrix.Identity(4)


def _apply_matrix_verts(obj: bpy.types.Object, mat: Matrix) -> None:
    for v in obj.data.vertices:
        v.co = mat @ v.co
    obj.data.update()


def _decimate_object(obj: bpy.types.Object, ratio: float) -> None:
    if ratio >= 0.99 or obj.type != "MESH" or len(obj.data.polygons) < 350:
        return
    mod = obj.modifiers.new(name="CleanDecimate", type="DECIMATE")
    mod.ratio = ratio
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)


def _create_mesh_obj(
    name: str,
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None = None,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    faces_py = faces.tolist() if isinstance(faces, np.ndarray) else faces
    mesh.from_pydata(verts.tolist(), [], faces_py)
    if uvs is not None:
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                vi = mesh.loops[li].vertex_index
                uv_layer.data[li].uv = (float(uvs[vi, 0]), 1.0 - float(uvs[vi, 1]))
    for p in mesh.polygons:
        p.use_smooth = True
    if mat:
        mesh.materials.append(mat)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def _make_uv_sphere_blender(
    cx: float,
    cy: float,
    cz: float,
    rx: float,
    ry: float,
    rz: float,
    nu: int = 28,
    nv: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sphere with equirectangular UV centered at -Y (Blender front = glTF +Z)."""
    verts, uvs = [], []
    for iv in range(nv):
        phi = (iv / (nv - 1)) * math.pi
        sp, cp = math.sin(phi), math.cos(phi)
        for iu in range(nu):
            theta = ((iu / nu) - 0.5) * 2.0 * math.pi
            st, ct = math.sin(theta), math.cos(theta)
            # +Y in Blender is back, -Y is front!
            verts.append([cx + rx * sp * st, cy - ry * sp * ct, cz + rz * cp])
            uvs.append([iu / nu, iv / (nv - 1)])
    faces = []
    for iv in range(nv - 1):
        for iu in range(nu):
            inext = (iu + 1) % nu
            a = iv * nu + iu
            b = iv * nu + inext
            c = (iv + 1) * nu + iu
            d = (iv + 1) * nu + inext
            faces.append([a, b, d, c])
    return np.array(verts, dtype=np.float32), np.array(uvs, dtype=np.float32), faces


def _loft_tube_blender(
    pts: list[Vector],
    rx_list: list[float],
    ry_list: list[float],
    nu: int = 24,
    pleat_amp: float = 0.0,
    pleat_freq: int = 0,
    v_range: tuple[float, float] = (0.0, 1.0),
    cap: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_rings = len(pts)
    verts, uvs = [], []
    for ri, p in enumerate(pts):
        if ri == 0:
            tan = pts[1] - pts[0]
        elif ri == n_rings - 1:
            tan = pts[-1] - pts[-2]
        else:
            tan = pts[ri + 1] - pts[ri - 1]
        tan = tan.normalized() if tan.length > 1e-6 else Vector((0, 0, 1))
        ref = Vector((0, -1, 0)) if abs(tan.y) < 0.90 else Vector((0, 0, 1))
        right = tan.cross(ref).normalized()
        fwd = right.cross(tan).normalized()
        v_val = v_range[0] + (ri / max(1, n_rings - 1)) * (v_range[1] - v_range[0])
        for iu in range(nu):
            ang = (iu / nu) * 2.0 * math.pi
            pleat = 1.0 + pleat_amp * math.sin(ang * pleat_freq) if pleat_freq > 0 else 1.0
            off = right * (math.sin(ang) * rx_list[ri] * pleat) + fwd * (math.cos(ang) * ry_list[ri] * pleat)
            verts.append(list(p + off))
            uvs.append([iu / nu, v_val])
    faces = []
    for ri in range(n_rings - 1):
        for iu in range(nu):
            inext = (iu + 1) % nu
            a = ri * nu + iu
            b = ri * nu + inext
            c = (ri + 1) * nu + iu
            d = (ri + 1) * nu + inext
            faces.append([a, b, d, c])
    if cap:
        vc = np.mean(verts[:nu], axis=0)
        cb_i = len(verts)
        verts.append(vc.tolist())
        uvs.append([0.5, v_range[0]])
        for iu in range(nu):
            faces.append([cb_i, (iu + 1) % nu, iu])
        vt = np.mean(verts[(n_rings - 1) * nu : n_rings * nu], axis=0)
        ct_i = len(verts)
        verts.append(vt.tolist())
        uvs.append([0.5, v_range[1]])
        base = (n_rings - 1) * nu
        for iu in range(nu):
            faces.append([ct_i, base + iu, base + (iu + 1) % nu])
    return np.array(verts, dtype=np.float32), np.array(uvs, dtype=np.float32), faces


# ---------------------------------------------------------------------------
# Sculpt Alignment & Straightening Pipeline
# ---------------------------------------------------------------------------
def _center_torso_spine(all_objs: list[bpy.types.Object]) -> None:
    """Shift figure so chest centers cleanly at (0,0,1.187) and gently align lower waist to (0,0)."""
    body = bpy.data.objects["Body"]
    pts = np.array([list(v.co) for v in body.data.vertices], dtype=np.float64)
    chest_sub = pts[(pts[:, 2] > 1.14) & (pts[:, 2] < 1.24) & (np.abs(pts[:, 0]) < 0.16)]
    cx, cy = float(chest_sub[:, 0].mean()), float(chest_sub[:, 1].mean())
    shift = Matrix.Translation(Vector((-cx, -cy, 0.0)))
    for o in all_objs:
        _apply_matrix_verts(o, shift)

    # Re-measure hips offset in z in [0.84, 0.94] and pull torso/belt gently onto X=0, Y=0 axis
    pts = np.array([list(v.co) for v in body.data.vertices], dtype=np.float64)
    hip_sub = pts[(pts[:, 2] > 0.84) & (pts[:, 2] < 0.94) & (np.abs(pts[:, 0]) < 0.18)]
    if len(hip_sub):
        hx, hy = float(hip_sub[:, 0].mean()), float(hip_sub[:, 1].mean())
        for o in all_objs:
            if o.type != "MESH" or o.name in ("Eyes", "Eyelash"):
                continue
            for v in o.data.vertices:
                z = v.co.z
                if 0.72 < z < 1.16:
                    w = max(0.0, min(1.0, (1.16 - z) / 0.30))
                    w = w * w * (3.0 - 2.0 * w)
                    v.co.x -= hx * w
                    v.co.y -= hy * w
            o.data.update()


def _straighten_head_assembly(
    head_objs: list[bpy.types.Object],
    body_obj: bpy.types.Object,
    eye_c_L: Vector,
    eye_c_R: Vector,
) -> tuple[Vector, Vector]:
    eye_mid_raw = 0.5 * (eye_c_L + eye_c_R)
    neck_pivot = Vector((eye_mid_raw.x * 0.25, eye_mid_raw.y * 0.65, 1.325))

    lr = eye_c_L - eye_c_R
    yaw_err = math.atan2(lr.y, lr.x)
    rot_yaw = Euler((0.0, 0.0, -yaw_err), "XYZ").to_matrix().to_4x4()
    lr_noyaw = rot_yaw.to_3x3() @ lr
    roll_err = math.atan2(lr_noyaw.z, lr_noyaw.x)
    rot_roll = Euler((0.0, roll_err, 0.0), "XYZ").to_matrix().to_4x4()
    rot_mat = rot_roll @ rot_yaw

    target_mid = Vector((0.0, -0.068, 1.488))
    new_eye_mid = neck_pivot + (rot_mat.to_3x3() @ (eye_mid_raw - neck_pivot))
    trans_after = target_mid - new_eye_mid
    full_tf = Matrix.Translation(neck_pivot + trans_after) @ rot_mat @ Matrix.Translation(-neck_pivot)

    for obj in head_objs:
        _apply_matrix_verts(obj, full_tf)

    z0, z1 = 1.275, 1.350
    for v in body_obj.data.vertices:
        z = v.co.z
        if z <= z0:
            continue
        t = min(1.0, (z - z0) / (z1 - z0))
        w = t * t * (3.0 - 2.0 * t)
        v.co = v.co.lerp(full_tf @ v.co, w)
    body_obj.data.update()

    return full_tf @ eye_c_L, full_tf @ eye_c_R


def _open_eyelids_sculpted(
    body_obj: bpy.types.Object,
    eyelash_src_obj: bpy.types.Object,
    eye_c_L: Vector,
    eye_c_R: Vector,
) -> tuple[Vector, Vector]:
    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    bm.verts.ensure_lookup_table()

    adj_L = Vector((eye_c_L.x, eye_c_L.y - 0.0055, eye_c_L.z - 0.0028))
    adj_R = Vector((eye_c_R.x, eye_c_R.y - 0.0055, eye_c_R.z - 0.0028))
    lash_pts = np.array([list(v.co) for v in eyelash_src_obj.data.vertices], dtype=np.float64)

    orbital_verts = []
    for ec in (adj_L, adj_R):
        dists_lash = np.linalg.norm(lash_pts - np.array([ec.x, ec.y + 0.0055, ec.z]), axis=1)
        near_lash = lash_pts[dists_lash < 0.040]
        seam_z = float(np.median(near_lash[:, 2])) if len(near_lash) else (ec.z - 0.005)

        for v in bm.verts:
            if v.co.y > ec.y + 0.005 or v.co.z < ec.z - 0.022 or v.co.z > ec.z + 0.028:
                continue
            dx = v.co.x - ec.x
            if abs(dx) > 0.021:
                continue
            et = dx / 0.0155
            env_x = math.exp(-max(0.0, abs(et) - 0.72) ** 2 / 0.08)
            almond = math.sqrt(max(0.0, 1.0 - min(0.99, et * et * 0.85)))
            dz = v.co.z - seam_z
            if -0.0010 <= dz <= 0.0155:
                # Calmer classical almond upper-lid lift (+7.4mm) so upper lid lightly kisses upper iris rim
                lift = math.exp(-(max(0.0, dz - 0.0010) / 0.0074) ** 2) * env_x
                v.co.z += 0.0074 * almond * lift
                if dz < 0.0040 and abs(et) < 0.94:
                    v.co.y = max(v.co.y, ec.y - 0.004)
                orbital_verts.append(v)
            elif -0.010 <= dz < -0.0010:
                # Subtle lower rim cradle (-0.8mm) so iris touches lower lid warmly
                drop = math.exp(-((-dz - 0.0014) / 0.0055) ** 2) * env_x
                v.co.z -= 0.0008 * almond * drop
                if dz > -0.0026 and abs(et) < 0.94:
                    v.co.y = max(v.co.y, ec.y - 0.006)
                orbital_verts.append(v)

    if orbital_verts:
        bmesh.ops.smooth_vert(bm, verts=list(set(orbital_verts)), factor=0.35, use_axis_x=True, use_axis_y=True, use_axis_z=True)

    bm.to_mesh(body_obj.data)
    bm.free()
    body_obj.data.update()
    return adj_L, adj_R


def _isolate_body_parts_and_symmetrize_arms(body_obj: bpy.types.Object) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    """
    Separate raw Body into:
      1) `Body_Upper` (clean torso + head + straightened & mirrored A-pose arms/hands)
      2) `Feet_Merged` (planted ZBrush bare foot straightened & mirrored cleanly onto both ankles)
    Also straighten `L` arm (+X) -> `REST_POS` direction and un-curl fingers smoothly before L->R mirror.
    """
    # Separate Body by loose parts to split upper body from the two bare feet
    bpy.ops.object.select_all(action="DESELECT")
    body_obj.select_set(True)
    bpy.context.view_layer.objects.active = body_obj
    bpy.ops.mesh.separate(type="LOOSE")
    parts = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    parts.sort(key=lambda o: len(o.data.vertices), reverse=True)
    upper_obj = parts[0]
    upper_obj.name = "Body_Upper"
    foot_candidates = parts[1:]

    # Pick the flat planted foot (lowest min_z & highest front-to-back flat ratio)
    flat_foot = min(foot_candidates, key=lambda o: min(v.co.z for v in o.data.vertices))
    for fc in foot_candidates:
        if fc is not flat_foot:
            bpy.data.objects.remove(fc, do_unlink=True)

    # Align flat ZBrush foot cleanly forward (-Y) with slight 10-deg Natya turnout at x=+0.095, min_z=0.0
    fpts = np.array([list(v.co) for v in flat_foot.data.vertices], dtype=np.float64)
    ank_top = fpts[fpts[:, 2] > fpts[:, 2].max() - 0.03]
    ank_c = ank_top.mean(axis=0)
    toe_pt = fpts[np.argmin(fpts[:, 1])] if abs(fpts[:, 1].min() - ank_c[1]) > 0.04 else fpts[np.argmax(np.linalg.norm(fpts[:, :2] - ank_c[:2], axis=1))]
    foot_vec = Vector((toe_pt[0] - ank_c[0], toe_pt[1] - ank_c[1], 0.0))
    # Rotate foot_vec onto forward -Y (+ 10 deg natural external turnout for L foot)
    cur_ang = math.atan2(foot_vec.x, -foot_vec.y)
    rot_f = Euler((0.0, 0.0, -cur_ang - math.radians(10.0)), "XYZ").to_matrix().to_4x4()
    _apply_matrix_verts(flat_foot, Matrix.Translation(Vector((-ank_c[0], -ank_c[1], -float(fpts[:, 2].min())))))
    _apply_matrix_verts(flat_foot, rot_f)
    _apply_matrix_verts(flat_foot, Matrix.Translation(Vector((0.095, 0.010, 0.0))))

    # Mirror L foot -> R foot
    foot_L = flat_foot
    foot_L.name = "Foot_L"
    foot_R_data = foot_L.data.copy()
    foot_R = bpy.data.objects.new("Foot_R", foot_R_data)
    bpy.context.collection.objects.link(foot_R)
    for v in foot_R.data.vertices:
        v.co.x = -v.co.x
    bm_r = bmesh.new()
    bm_r.from_mesh(foot_R.data)
    bmesh.ops.reverse_faces(bm_r, faces=bm_r.faces)
    bm_r.to_mesh(foot_R.data)
    bm_r.free()
    foot_R.data.update()

    # Now straighten Upper Body's clean Left Arm (+X) into exact GLTF_BONES A-pose direction & un-curl fingers
    # First inspect exact raw left arm centerline points after torso centering
    upts = np.array([list(v.co) for v in upper_obj.data.vertices], dtype=np.float64)
    sh_raw = Vector(upts[(upts[:, 0] > 0.15) & (upts[:, 0] < 0.18) & (upts[:, 2] < 1.32)].mean(axis=0).tolist())
    el_raw = Vector(upts[(upts[:, 0] > 0.32) & (upts[:, 0] < 0.37) & (upts[:, 2] < 1.32)].mean(axis=0).tolist())
    wr_raw = Vector(upts[(upts[:, 0] > 0.51) & (upts[:, 0] < 0.55) & (upts[:, 2] < 1.32)].mean(axis=0).tolist())
    ft_raw = Vector(upts[np.argmax(upts[:, 0])].tolist())

    sh_t = BONE_POS_BLENDER["upperArm_L"]
    el_t = BONE_POS_BLENDER["forearm_L"]
    wr_t = BONE_POS_BLENDER["hand_L"]

    def seg_rot(p0_a: Vector, p1_a: Vector, p0_b: Vector, p1_b: Vector) -> Matrix:
        da = (p1_a - p0_a).normalized()
        db = (p1_b - p0_b).normalized()
        q = da.rotation_difference(db)
        return q.to_matrix().to_4x4()

    r_upper = seg_rot(sh_raw, el_raw, sh_t, el_t)
    r_fore = seg_rot(el_raw, wr_raw, el_t, wr_t)
    r_hand = seg_rot(wr_raw, ft_raw, wr_t, wr_t + (el_t - sh_t).normalized() * 0.17)
    arm_axis = (wr_t - sh_t).normalized()

    # Transform right-of-torso (+X > 0.125) vertices cleanly along segmented chain
    bm = bmesh.new()
    bm.from_mesh(upper_obj.data)
    bm.verts.ensure_lookup_table()

    # Trim Body cleanly below hips/navel (z < 0.870) & clear raised bent right shoulder/arm/hand (-X < -0.088) leaving central neck intact!
    del_verts = []
    for v in bm.verts:
        if v.co.z < 0.870:
            del_verts.append(v)
        elif v.co.x < -0.088 and v.co.z < 1.335:
            del_verts.append(v)
        elif v.co.x < -0.105 and v.co.z < 1.58:
            del_verts.append(v)
    if del_verts:
        bmesh.ops.delete(bm, geom=del_verts, context="VERTS")
        bm.verts.ensure_lookup_table()

    for v in bm.verts:
        if v.co.x <= 0.148 or v.co.z > 1.33:
            continue
        blend_sh = min(1.0, (v.co.x - 0.148) / 0.055)
        blend_sh = blend_sh * blend_sh * (3.0 - 2.0 * blend_sh)

        if v.co.x <= el_raw.x:
            t_v = sh_t + (r_upper.to_3x3() @ (v.co - sh_raw))
            v.co = v.co.lerp(t_v, blend_sh)
        elif v.co.x <= wr_raw.x:
            t_el = min(1.0, max(0.0, (v.co.x - (el_raw.x - 0.025)) / 0.050))
            v_up = sh_t + (r_upper.to_3x3() @ (v.co - sh_raw))
            v_fo = el_t + (r_fore.to_3x3() @ (v.co - el_raw))
            v.co = v_up.lerp(v_fo, t_el * t_el * (3.0 - 2.0 * t_el))
        else:
            # Hand & fingers past wrist: rotate cleanly onto arm plane and gently relax finger curl
            t_wr = min(1.0, max(0.0, (v.co.x - (wr_raw.x - 0.015)) / 0.030))
            v_fo = el_t + (r_fore.to_3x3() @ (v.co - el_raw))
            p_ha = wr_t + (r_hand.to_3x3() @ (v.co - wr_raw))
            rel = p_ha - wr_t
            along = rel.dot(arm_axis)
            if along > 0.04:
                # Flatten curled vertical sag softly toward the anatomical palm plane
                ortho = rel - arm_axis * along
                curl_relax = max(0.32, 1.0 - max(0.0, (along - 0.04) / 0.13) * 0.65)
                p_ha = wr_t + arm_axis * along + Vector((ortho.x, ortho.y * curl_relax, ortho.z * curl_relax))
            v.co = v_fo.lerp(p_ha, t_wr * t_wr * (3.0 - 2.0 * t_wr))

    # Mirror ONLY clean L Shoulder/Arm (+X >= 0.084, z < 1.335) cleanly onto -X leaving central throat seamless!
    arm_faces = [f for f in bm.faces if all(v.co.x >= 0.084 and v.co.z < 1.335 for v in f.verts)]
    ret = bmesh.ops.duplicate(bm, geom=arm_faces)
    dup_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    dup_faces = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMFace)]
    for dv in dup_verts:
        dv.co.x = -dv.co.x
    bmesh.ops.reverse_faces(bm, faces=dup_faces)
    seam_r = [v for v in bm.verts if -0.098 <= v.co.x <= -0.072 and v.co.z < 1.345]
    bmesh.ops.remove_doubles(bm, verts=seam_r, dist=0.012)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bmesh.ops.smooth_vert(bm, verts=[v for v in bm.verts if -0.105 <= v.co.x <= -0.070 and v.co.z < 1.345], factor=0.40, use_axis_x=True, use_axis_y=True, use_axis_z=True)

    # Gently tuck bare sculpted torso/armpit skin behind Blouse_Yoke & Blouse_Sleeve so chest/armpit skin never pokes out
    for v in bm.verts:
        if abs(v.co.x) < 0.162 and 0.87 < v.co.z < 1.248:
            tuck_x = max(0.0, 1.0 - (abs(v.co.x) / 0.162) ** 4)
            tuck_z = min(1.0, max(0.0, (1.248 - v.co.z) / 0.035))
            tw = 0.38 * tuck_x * tuck_z
            v.co.x *= (1.0 - tw * 0.55)
            v.co.y *= (1.0 - tw)

    bm.to_mesh(upper_obj.data)
    bm.free()
    upper_obj.data.update()
    return upper_obj, foot_L, foot_R


# ---------------------------------------------------------------------------
# 52 ARKit Shape Keys on Straightened ZBrush Head & Eyelash Cards
# ---------------------------------------------------------------------------
def _add_arkit_52_shape_keys(
    head_obj: bpy.types.Object,
    lash_obj: bpy.types.Object,
    eye_L: Vector,
    eye_R: Vector,
    mouth_z: float,
) -> None:
    """Compute anatomical vertex offsets for Basis + all 52 ARKit blendshapes cleanly in Blender."""
    for obj in (head_obj, lash_obj):
        if obj.data.shape_keys:
            obj.shape_key_clear()
        obj.shape_key_add(name="Basis", from_mix=False)

        pts = np.array([list(v.co) for v in obj.data.vertices], dtype=np.float32)
        x = pts[:, 0]
        y = pts[:, 1]  # forward is negative -Y
        z = pts[:, 2]

        front = np.clip((-y - 0.020) / 0.065, 0.0, 1.0)
        upper_face = np.clip((z - (mouth_z - 0.025)) / 0.045, 0.0, 1.0) * front
        side_L = np.clip(x / 0.015 + 0.5, 0.0, 1.0) * front
        side_R = np.clip(-x / 0.015 + 0.5, 0.0, 1.0) * front

        mouth_env = np.exp(-((x / 0.036) ** 2 + ((z - mouth_z) / 0.024) ** 2)) * front
        jaw_env = np.exp(-((x / 0.048) ** 2 + ((z - (mouth_z - 0.020)) / 0.030) ** 2)) * front * (z < mouth_z + 0.002)
        up_lip = mouth_env * np.clip((z - (mouth_z - 0.001)) / 0.005, 0.0, 1.0) * np.clip((mouth_z + 0.016 - z) / 0.009, 0.0, 1.0)
        lo_lip = mouth_env * np.clip((mouth_z + 0.001 - z) / 0.005, 0.0, 1.0) * np.clip((z - (mouth_z - 0.020)) / 0.012, 0.0, 1.0)

        deltas = {name: np.zeros((len(pts), 3), dtype=np.float32) for name in ARKIT_52_NAMES}

        def assign(name: str, dx: Any = 0.0, dy: Any = 0.0, dz: Any = 0.0) -> None:
            m = deltas[name]
            m[:, 0] = dx
            m[:, 1] = -np.asarray(dy, dtype=np.float32)  # +forward glTF = -Y Blender!
            m[:, 2] = dz

        brow_c_in = np.exp(-((np.abs(x) - 0.013) / 0.012) ** 2 - ((z - (eye_L.z + 0.020)) / 0.014) ** 2) * upper_face
        assign("browInnerUp", dz=0.0055 * brow_c_in, dy=0.0012 * brow_c_in)

        for tag, sx, ec, s_mask in (("Left", 1.0, eye_L, side_L), ("Right", -1.0, eye_R, side_R)):
            bw = np.exp(-(((x - ec.x) / 0.020) ** 2 + ((z - (ec.z + 0.020)) / 0.014) ** 2)) * upper_face
            bo = np.exp(-(((x - (ec.x + sx * 0.014)) / 0.014) ** 2 + ((z - (ec.z + 0.019)) / 0.013) ** 2)) * upper_face
            assign(f"browDown{tag}", dx=-sx * 0.0024 * bw, dz=-0.0044 * bw, dy=0.0010 * bw)
            assign(f"browOuterUp{tag}", dz=0.0050 * bo, dy=0.0008 * bo)

            dx_e = x - ec.x
            dz_e = z - ec.z
            r_eye = (dx_e / 0.017) ** 2 + (dz_e / 0.012) ** 2
            eye_m = np.exp(-r_eye) * upper_face
            up_lid = eye_m * np.clip((dz_e + 0.003) / 0.006, 0.0, 1.0)
            lo_lid = eye_m * np.clip((-dz_e + 0.002) / 0.006, 0.0, 1.0)
            assign(f"eyeBlink{tag}", dz=-0.0105 * up_lid + 0.0028 * lo_lid, dy=0.0045 * up_lid)
            assign(f"eyeWide{tag}", dz=0.0040 * up_lid - 0.0022 * lo_lid, dy=-0.0012 * up_lid)
            assign(f"eyeSquint{tag}", dz=-0.0018 * up_lid + 0.0038 * lo_lid, dy=0.0015 * lo_lid)
            assign(f"eyeLookUp{tag}", dz=0.0022 * up_lid + 0.0014 * lo_lid)
            assign(f"eyeLookDown{tag}", dz=-0.0025 * up_lid - 0.0012 * lo_lid)
            assign(f"eyeLookIn{tag}", dx=-sx * 0.0014 * eye_m)
            assign(f"eyeLookOut{tag}", dx=sx * 0.0014 * eye_m)

            chk_w = np.exp(-(((x - sx * 0.042) / 0.024) ** 2 + ((z - (mouth_z + 0.032)) / 0.024) ** 2)) * front
            assign(f"cheekSquint{tag}", dz=0.0042 * chk_w + 0.0022 * lo_lid, dy=0.0028 * chk_w)
            sneer = np.exp(-(((x - sx * 0.016) / 0.011) ** 2 + ((z - (mouth_z + 0.034)) / 0.012) ** 2)) * front
            assign(f"noseSneer{tag}", dz=0.0040 * sneer, dy=0.0020 * sneer)

            corner = mouth_env * np.clip((sx * x - 0.004) / 0.018, 0.0, 1.0)
            assign(f"mouthSmile{tag}", dx=sx * 0.0046 * corner, dz=0.0060 * corner + 0.0018 * chk_w, dy=-0.0010 * corner + 0.0018 * chk_w)
            assign(f"mouthFrown{tag}", dx=sx * 0.0015 * corner, dz=-0.0050 * corner, dy=-0.0010 * corner)
            assign(f"mouthDimple{tag}", dx=sx * 0.0026 * corner, dy=-0.0020 * corner)
            assign(f"mouthStretch{tag}", dx=sx * 0.0055 * corner, dz=-0.0008 * corner, dy=-0.0010 * corner)
            assign(f"mouthPress{tag}", dz=-0.0020 * up_lip * s_mask + 0.0020 * lo_lip * s_mask, dy=-0.0010 * mouth_env * s_mask)
            assign(f"mouthUpperUp{tag}", dz=0.0042 * up_lip * s_mask, dy=0.0005 * up_lip * s_mask)
            assign(f"mouthLowerDown{tag}", dz=-0.0048 * lo_lip * s_mask, dy=0.0005 * lo_lip * s_mask)

        cheek_both = (
            np.exp(-(((x - 0.042) / 0.026) ** 2 + ((z - (mouth_z + 0.022)) / 0.026) ** 2))
            + np.exp(-(((x + 0.042) / 0.026) ** 2 + ((z - (mouth_z + 0.022)) / 0.026) ** 2))
        ) * front
        assign("cheekPuff", dx=np.sign(x) * 0.0062 * cheek_both, dy=0.0080 * cheek_both)
        assign("jawOpen", dz=-0.0125 * jaw_env - 0.0080 * lo_lip)
        assign("jawForward", dy=0.0065 * jaw_env)
        assign("jawLeft", dx=0.0060 * jaw_env)
        assign("jawRight", dx=-0.0060 * jaw_env)

        puck_w = np.exp(-((x / 0.024) ** 2 + ((z - mouth_z) / 0.016) ** 2)) * front
        assign("mouthPucker", dx=-x * 0.26 * puck_w, dy=0.0060 * puck_w)
        assign("mouthFunnel", dx=-x * 0.14 * puck_w, dz=0.0030 * up_lip - 0.0038 * lo_lip, dy=0.0050 * puck_w)
        assign("mouthClose", dz=-0.0026 * up_lip + 0.0032 * lo_lip)
        assign("mouthLeft", dx=0.0052 * mouth_env)
        assign("mouthRight", dx=-0.0052 * mouth_env)
        assign("mouthRollUpper", dz=-0.0020 * up_lip, dy=-0.0038 * up_lip)
        assign("mouthRollLower", dz=0.0022 * lo_lip, dy=-0.0038 * lo_lip)
        assign("mouthShrugUpper", dz=0.0036 * up_lip, dy=0.0020 * up_lip)
        assign("mouthShrugLower", dz=0.0038 * lo_lip, dy=0.0020 * lo_lip)
        assign("tongueOut", dz=-0.0052 * lo_lip, dy=-0.0015 * lo_lip)

        for name in ARKIT_52_NAMES:
            sk = obj.shape_key_add(name=name, from_mix=False)
            sk.value = 0.0
            d = deltas[name]
            moved = pts + d
            sk.data.foreach_set("co", moved.ravel().tolist())
        if obj.data.shape_keys:
            obj.data.shape_keys.key_blocks[0].value = 1.0
            for kb in obj.data.shape_keys.key_blocks[1:]:
                kb.value = 0.0
            obj.active_shape_key_index = 0


# ---------------------------------------------------------------------------
# Armature Construction & Clean Skinning (Zero Spikes!)
# ---------------------------------------------------------------------------
def _create_62_bone_armature() -> bpy.types.Object:
    arm_data = bpy.data.armatures.new("NrityaArmature")
    arm_obj = bpy.data.objects.new("NrityaArmature", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    eb_map: dict[str, bpy.types.EditBone] = {}
    for bname, parent_name, gpos in GLTF_BONES:
        eb = arm_data.edit_bones.new(bname)
        head = _gltf_to_blender(gpos)
        eb.head = head
        # World +Z head->tail with roll=0 guarantees Identity World Quaternion in glTF!
        eb.tail = head + Vector((0.0, 0.0, 0.045))
        eb.roll = 0.0
        eb.use_connect = False
        if parent_name and parent_name in eb_map:
            eb.parent = eb_map[parent_name]
        eb_map[bname] = eb

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def _bind_rigid_to_bone(obj: bpy.types.Object, arm_obj: bpy.types.Object, bone_name: str) -> None:
    obj.parent = arm_obj
    obj.vertex_groups.clear()
    vg = obj.vertex_groups.new(name=bone_name)
    vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    for mod in list(obj.modifiers):
        if mod.type == "ARMATURE":
            obj.modifiers.remove(mod)
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj


def _bind_anatomical_body_weights(obj: bpy.types.Object, arm_obj: bpy.types.Object) -> None:
    """Bind upper Body & Arms cleanly using exact ZBrush bone segment coordinates (never grabs cross-shell!)."""
    pts = np.array([list(v.co) for v in obj.data.vertices], dtype=np.float64)
    vgroups = {name: obj.vertex_groups.new(name=name) for name, _, _ in GLTF_BONES}

    def add_w(vi: int, bname: str, w: float) -> None:
        if w > 1e-4:
            vgroups[bname].add([vi], float(w), "ADD")

    sh_L = BONE_POS_BLENDER["upperArm_L"]
    el_L = BONE_POS_BLENDER["forearm_L"]
    wr_L = BONE_POS_BLENDER["hand_L"]
    arm_dir_L = (wr_L - el_L).normalized()

    sh_R = BONE_POS_BLENDER["upperArm_R"]
    el_R = BONE_POS_BLENDER["forearm_R"]
    wr_R = BONE_POS_BLENDER["hand_R"]
    arm_dir_R = (wr_R - el_R).normalized()

    for vi, p in enumerate(pts):
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        pv = Vector((x, y, z))
        in_arm = False
        if abs(x) > 0.145 and z < 1.37:
            side = "L" if x > 0 else "R"
            sh = sh_L if side == "L" else sh_R
            el = el_L if side == "L" else el_R
            wr = wr_L if side == "L" else wr_R
            ad = arm_dir_L if side == "L" else arm_dir_R
            arm_u = (el - sh).normalized()
            along_arm = (pv - sh).dot(arm_u)
            perp_arm = (pv - sh - arm_u * max(0.0, along_arm)).length
            in_arm = perp_arm < 0.095 or along_arm >= (el - sh).length * 0.85

        if in_arm:
            # Left or Right Arm + Fingers
            s_arm = along_arm / (el - sh).length
            if s_arm < 0.12:
                add_w(vi, "chest", 1.0 - s_arm / 0.12 if s_arm > 0 else 1.0)
                add_w(vi, f"upperArm_{side}", max(0.0, s_arm / 0.12))
            elif s_arm <= 0.85:
                add_w(vi, f"upperArm_{side}", 1.0)
            elif (pv - el).dot(ad) < 0.02:
                t = max(0.0, min(1.0, (s_arm - 0.85) / 0.30))
                add_w(vi, f"upperArm_{side}", 1.0 - t)
                add_w(vi, f"forearm_{side}", t)
            else:
                s_fa = (pv - el).dot(ad) / (wr - el).length
                if s_fa < 0.90:
                    add_w(vi, f"forearm_{side}", 1.0)
                elif s_fa < 1.05:
                    t = (s_fa - 0.90) / 0.15
                    add_w(vi, f"forearm_{side}", 1.0 - t)
                    add_w(vi, f"hand_{side}", t)
                else:
                    # Hand & 5 articulated fingers weighted by nearest finger chain
                    rel = pv - wr
                    along = rel.dot(ad)
                    if along < 0.042:
                        add_w(vi, f"hand_{side}", 1.0)
                    else:
                        best_seg, best_d = f"hand_{side}", 99.0
                        for fname in ("thumb", "index", "middle", "ring", "pinky"):
                            for seg in (1, 2, 3):
                                bp = BONE_POS_BLENDER[f"{fname}{seg}_{side}"]
                                d = (pv - bp).length
                                if d < best_d:
                                    best_d = d
                                    best_seg = f"{fname}{seg}_{side}"
                        add_w(vi, best_seg, 0.82)
                        add_w(vi, f"hand_{side}", 0.18)
        else:
            # Central Torso / Neck / Head
            if z < 0.98:
                t = max(0.0, min(1.0, (z - 0.88) / 0.10))
                add_w(vi, "hips", 1.0 - t)
                add_w(vi, "spine", t)
            elif z < 1.15:
                t = max(0.0, min(1.0, (z - 1.02) / 0.13))
                add_w(vi, "spine", 1.0 - t)
                add_w(vi, "chest", t)
            elif z < 1.29:
                add_w(vi, "chest", 1.0)
            elif z < 1.35:
                t = max(0.0, min(1.0, (z - 1.29) / 0.06))
                add_w(vi, "chest", 1.0 - t)
                add_w(vi, "neck", t)
            elif z < 1.40:
                t = max(0.0, min(1.0, (z - 1.35) / 0.05))
                add_w(vi, "neck", 1.0 - t)
                add_w(vi, "head", t)
            else:
                add_w(vi, "head", 1.0)

    obj.parent = arm_obj
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj


def _bind_foot_weights(obj: bpy.types.Object, arm_obj: bpy.types.Object, side: str) -> None:
    """Bind planted ZBrush foot smoothly across shin (top collar), foot (heel/arch), toe (forefoot)."""
    pts = np.array([list(v.co) for v in obj.data.vertices], dtype=np.float64)
    vgroups = {name: obj.vertex_groups.new(name=name) for name, _, _ in GLTF_BONES}
    for vi, p in enumerate(pts):
        y, z = float(p[1]), float(p[2])
        if z > 0.085:
            t = min(1.0, (z - 0.085) / 0.060)
            vgroups[f"shin_{side}"].add([vi], float(t), "ADD")
            vgroups[f"foot_{side}"].add([vi], float(1.0 - t), "ADD")
        elif y < -0.055:
            t = min(1.0, (-0.055 - y) / 0.030)
            vgroups[f"foot_{side}"].add([vi], float(1.0 - t), "ADD")
            vgroups[f"toe_{side}"].add([vi], float(t), "ADD")
        else:
            vgroups[f"foot_{side}"].add([vi], 1.0, "ADD")
    obj.parent = arm_obj
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj


def _build_pleated_dhoti_and_visiri(
    arm_obj: bpy.types.Object,
    silk_mat: bpy.types.Material,
    zari_mat: bpy.types.Material,
    gold_mat: bpy.types.Material,
) -> None:
    """Create Kanjeevaram crimson + gold pleated Dhoti legs, Ghungroos, and spring-bone Visiri fan."""
    # Pelvis skirt base (overlaps 3cm inside Oddiyanam & hides upper thigh rings smoothly) + 2 Dhoti leg pants
    p_pts = [Vector((0.0, -0.002, z)) for z in np.linspace(0.68, 0.895, 7)]
    pv, puv, pf = _loft_tube_blender(p_pts, [0.198, 0.192, 0.184, 0.174, 0.164, 0.154, 0.142], [0.140, 0.134, 0.128, 0.120, 0.114, 0.106, 0.100], nu=36, pleat_amp=0.025, pleat_freq=10)
    p_obj = _create_mesh_obj("Dhoti_Pelvis", pv, pf, puv, silk_mat)
    _bind_rigid_to_bone(p_obj, arm_obj, "hips")

    for side, sx in (("L", 1.0), ("R", -1.0)):
        sh_p = BONE_POS_BLENDER[f"upperArm_{side}"]
        el_p = BONE_POS_BLENDER[f"forearm_{side}"]
        zsl_pts = [sh_p + (el_p - sh_p) * f for f in (0.45, 0.54)]
        zsl_v, zsl_uv, zsl_f = _loft_tube_blender(zsl_pts, [0.049, 0.047], [0.047, 0.045], nu=22)
        zsl_obj = _create_mesh_obj(f"Blouse_Zari_{side}", zsl_v, zsl_f, zsl_uv, zari_mat)
        _bind_rigid_to_bone(zsl_obj, arm_obj, f"upperArm_{side}")

        hp = _gltf_to_blender((sx * 0.095, 0.835, 0.0))
        kn = _gltf_to_blender((sx * 0.095, 0.455, 0.005))
        an = _gltf_to_blender((sx * 0.095, 0.075, -0.010))
        fracs = [0.00, 0.18, 0.38, 0.62, 0.86, 1.0, 1.15, 1.38, 1.62, 1.78]
        pts = [hp + (kn - hp) * f if f <= 1.0 else kn + (an - kn) * (f - 1.0) for f in fracs]
        rxs = [0.068, 0.092, 0.104, 0.094, 0.076, 0.068, 0.066, 0.060, 0.048, 0.042]
        rys = [0.066, 0.088, 0.096, 0.088, 0.072, 0.066, 0.064, 0.058, 0.046, 0.040]
        lv, luv, lf = _loft_tube_blender(pts, rxs, rys, nu=24, pleat_amp=0.055, pleat_freq=8)
        l_obj = _create_mesh_obj(f"Dhoti_Leg_{side}", lv, lf, luv, silk_mat)
        vgs = {n: l_obj.vertex_groups.new(name=n) for n in ("hips", f"thigh_{side}", f"shin_{side}")}
        for vi, pt in enumerate(lv):
            z = float(pt[2])
            if z > 0.78:
                t = min(1.0, (0.83 - z) / 0.05)
                vgs["hips"].add([vi], max(0.0, 1.0 - t), "ADD")
                vgs[f"thigh_{side}"].add([vi], min(1.0, max(0.0, t)), "ADD")
            elif z > 0.42:
                t = min(1.0, max(0.0, (0.50 - z) / 0.10))
                vgs[f"thigh_{side}"].add([vi], 1.0 - t, "ADD")
                vgs[f"shin_{side}"].add([vi], t, "ADD")
            else:
                vgs[f"shin_{side}"].add([vi], 1.0, "ADD")
        l_obj.parent = arm_obj
        l_obj.modifiers.new(name="Armature", type="ARMATURE").object = arm_obj

        # Gold Zari ankle cuff + 3-row brass Ghungroos
        c_pts = [kn + (an - kn) * f for f in (0.76, 0.82, 0.87)]
        cv, cuv, cf = _loft_tube_blender(c_pts, [0.044, 0.042, 0.040], [0.042, 0.040, 0.038], nu=20)
        c_obj = _create_mesh_obj(f"Ankle_Zari_{side}", cv, cf, cuv, zari_mat)
        _bind_rigid_to_bone(c_obj, arm_obj, f"shin_{side}")

        gv_all, guv_all, gf_all = [], [], []
        off = 0
        for row_f, br in ((0.885, 0.0080), (0.912, 0.0082), (0.938, 0.0078)):
            gp = kn + (an - kn) * row_f
            for bi in range(14):
                ang = (bi / 14) * 2.0 * math.pi + (0.2 if row_f > 0.90 else 0.0)
                sv, suv, sf = _make_uv_sphere_blender(gp.x + math.cos(ang) * 0.040, gp.y + math.sin(ang) * 0.040, gp.z, br, br, br, nu=10, nv=8)
                gv_all.append(sv); guv_all.append(suv); gf_all.extend((np.asarray(sf, dtype=np.int32) + off).tolist())
                off += len(sv)
        g_obj = _create_mesh_obj(f"Ghungroos_{side}", np.vstack(gv_all), gf_all, np.vstack(guv_all), gold_mat)
        _bind_rigid_to_bone(g_obj, arm_obj, f"shin_{side}")

    # Central Pleated Visiri Fan (spring-bone weighted lower 50% -> visiri_L / visiri_C / visiri_R!)
    cols, rows = 37, 20
    verts, uvs = np.zeros((rows * cols, 3), dtype=np.float32), np.zeros((rows * cols, 2), dtype=np.float32)
    for ir in range(rows):
        vt = ir / (rows - 1)
        z = 0.865 - vt * 0.640
        hw = 0.075 + vt * 0.165
        pd = 0.004 + vt * 0.018
        for ic in range(cols):
            ut = ic / (cols - 1)
            su = ut * 2.0 - 1.0
            x = su * hw
            pw = math.sin(su * math.pi * 11.0)
            y = -(0.114 + 0.028 * (1.0 - su * su) + vt * 0.018 + pd * pw)
            idx = ir * cols + ic
            verts[idx] = [x, y, z]
            uvs[idx] = [ut, vt]

    f_crimson, f_zari = [], []
    for ir in range(rows - 1):
        vm = (ir + 0.5) / (rows - 1)
        for ic in range(cols - 1):
            um = (ic + 0.5) / (cols - 1)
            a, b = ir * cols + ic, ir * cols + ic + 1
            c, d = (ir + 1) * cols + ic, (ir + 1) * cols + ic + 1
            tgt = f_zari if ((vm > 0.56) or (abs(um - 0.5) < 0.11)) else f_crimson
            tgt.append([a, c, d, b])

    v_obj = _create_mesh_obj("Visiri_Fan", verts, np.array(f_crimson + f_zari, dtype=np.int32), uvs, silk_mat)
    v_obj.data.materials.append(zari_mat)
    n_c = len(f_crimson)
    for pi, p in enumerate(v_obj.data.polygons):
        p.material_index = 0 if pi < n_c else 1
    vgs = {n: v_obj.vertex_groups.new(name=n) for n in ("hips", "thigh_L", "thigh_R", "shin_L", "shin_R", "visiri_L", "visiri_C", "visiri_R")}
    for ir in range(rows):
        vt = ir / (rows - 1)
        w_sp = float(np.clip((vt - 0.45) / 0.55, 0.0, 1.0)) * 0.44
        w_st = 1.0 - w_sp
        w_hp = max(0.0, 1.0 - vt * 1.45) * w_st
        w_lg = w_st - w_hp
        sh_f = float(np.clip((vt - 0.55) / 0.45, 0.0, 1.0))
        th_f = 1.0 - sh_f
        for ic in range(cols):
            idx = ir * cols + ic
            su = (ic / (cols - 1)) * 2.0 - 1.0
            side = "L" if su >= 0 else "R"
            b_sp = "visiri_C" if abs(su) < 0.34 else f"visiri_{side}"
            vgs["hips"].add([idx], w_hp, "ADD")
            vgs[f"thigh_{side}"].add([idx], w_lg * th_f, "ADD")
            vgs[f"shin_{side}"].add([idx], w_lg * sh_f, "ADD")
            vgs[b_sp].add([idx], w_sp, "ADD")
    v_obj.parent = arm_obj
    v_obj.modifiers.new(name="Armature", type="ARMATURE").object = arm_obj


def _render_check_views() -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    scene.render.engine = next((e for e in engines if "EEVEE" in e), engines[0])
    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    if not scene.world:
        scene.world = bpy.data.worlds.new("W")
    bg = scene.world.node_tree.nodes.get("Background") if scene.world.node_tree else None
    if bg:
        bg.inputs[0].default_value = (0.08, 0.04, 0.05, 1.0)
    if not any(o.type == "LIGHT" for o in bpy.data.objects):
        bpy.ops.object.light_add(type="AREA", location=(0.8, -2.0, 2.0))
        bpy.context.active_object.data.energy = 180.0
        bpy.ops.object.light_add(type="AREA", location=(-0.9, -1.6, 1.5))
        bpy.context.active_object.data.energy = 110.0
    cam = scene.camera
    if not cam:
        bpy.ops.object.camera_add()
        cam = bpy.context.active_object
        scene.camera = cam

    for fname, pos, tgt in (
        ("apose_v2_face.png", (0.0, -0.46, 1.48), (0.0, -0.05, 1.47)),
        ("apose_v2_full.png", (0.0, -2.75, 0.85), (0.0, 0.0, 0.82)),
    ):
        cam.location = Vector(pos)
        cam.rotation_euler = (Vector(tgt) - cam.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(PREVIEW_DIR / fname)
        bpy.ops.render.render(write_still=True)


# ---------------------------------------------------------------------------
# Main Full Blender Build Pipeline
# ---------------------------------------------------------------------------
def build_blender_dancer(
    fbx_path: Path,
    blend_out: Path,
    glb_out: Path,
    render_check: bool = True,
) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(fbx_path))

    all_meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in all_meshes:
        if o.data and o.data.users > 1:
            o.data = o.data.copy()
        _bake_world_transform(o)
        _apply_matrix_verts(o, Matrix.Scale(1.11, 4))

    _center_torso_spine(all_meshes)

    body = bpy.data.objects["Body"]
    eyes = bpy.data.objects["Eyes"]
    eyelash = bpy.data.objects["Eyelash"]
    saree = bpy.data.objects["Saree"]

    epts = np.array([list(v.co) for v in eyes.data.vertices], dtype=np.float64)
    ex_mid = epts[:, 0].mean()
    c_L = Vector(epts[epts[:, 0] >= ex_mid].mean(axis=0).tolist())
    c_R = Vector(epts[epts[:, 0] < ex_mid].mean(axis=0).tolist())

    skull_props = [
        o for o in all_meshes
        if o.name in (
            "Eyes", "Eyelash", "Sphere", "Cube.002", "Cube.003", "Cube.004", "Cube.005", "Cube.006",
            "Cube.007", "Cube.008", "Cube.009", "Cube.010", "Cube.011",
            "Plane", "Plane.002", "Plane.003", "Plane.011", "Plane.012",
            "Plane.014", "Plane.015", "Plane.020", "Plane.021", "Plane.022",
            "Circle.001", "Circle.002", "BezierCurve.001", "BezierCurve.003", "BezierCurve.004",
        )
    ]

    new_L, new_R = _straighten_head_assembly(skull_props, body, c_L, c_R)
    eye_L, eye_R = _open_eyelids_sculpted(body, eyelash, new_L, new_R)

    # Straighten & mirror clean ZBrush Arm + Hand + Feet
    upper_body, foot_L, foot_R = _isolate_body_parts_and_symmetrize_arms(body)

    # Trim ZBrush Saree cleanly along natural diagonal pallu drape (no jagged stair-step notch)
    bm_s = bmesh.new()
    bm_s.from_mesh(saree.data)
    bm_s.verts.ensure_lookup_table()
    s_del = []
    for v in bm_s.verts:
        max_pallu_z = 1.185 + max(0.0, min(0.065, (v.co.x - 0.01) * 0.55))
        if v.co.z < 0.862 or abs(v.co.x) > 0.136 or v.co.z > max_pallu_z:
            s_del.append(v)
    if s_del:
        bmesh.ops.delete(bm_s, geom=s_del, context="VERTS")
    bm_s.to_mesh(saree.data)
    bm_s.free()
    saree.data.update()
    _decimate_object(saree, 0.30)

    # Remove old posed leg/pajama & raw loose curves not needed
    for drop_name in ("Pajama", "BezierCurve.002", "BezierCircle"):
        if drop_name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[drop_name], do_unlink=True)

    # Keep filigree temple crown headband (Plane, Plane.011) high detail; decimate repetitive jasmine/beads cleanly
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name.startswith(("Cube.", "Plane.", "Plane")):
            if obj.name in ("Plane.014", "Plane.003", "Plane.020"):
                continue
            if obj.name in ("Plane", "Plane.011") and len(obj.data.polygons) > 4000:
                _decimate_object(obj, 0.55)
            elif len(obj.data.polygons) > 4000:
                _decimate_object(obj, 0.22)

    # Calibrated subtle rose lip seam (mouth_z = 1.421) centered cleanly over ZBrush closed mouth
    up_pts = np.array([list(v.co) for v in upper_body.data.vertices], dtype=np.float64)
    face_sub = up_pts[(up_pts[:, 2] > 1.38) & (up_pts[:, 1] < -0.05) & (np.abs(up_pts[:, 0]) < 0.05)]
    nose_z = float(face_sub[np.argmin(face_sub[:, 1]), 2])
    mouth_z = float(nose_z - 0.0285)  # centers cleanly over ZBrush closed lip parting groove (1.418)
    brow_z = float(eye_L.z + 0.0195)
    bindi_z = float(eye_L.z + 0.0295)

    # Replace Eyes with clean UV-mapped dual eyeball spheres (centered cleanly at eye_L / eye_R)
    bpy.data.objects.remove(eyes, do_unlink=True)
    # Remove clunky solid raw Eyelash and replace with curved feathered alpha EyelashCards
    bpy.data.objects.remove(eyelash, do_unlink=True)

    # Create clean PBR Materials using our native Blender-packed textures & normal maps
    def mk_pbr(
        name: str,
        img: bpy.types.Image | None = None,
        base_col=(0.8, 0.8, 0.8, 1.0),
        rough=0.5,
        metal=0.0,
        alpha_blend=False,
        double_sided=True,
        normal_img: bpy.types.Image | None = None,
        normal_strength: float = 0.3,
    ) -> bpy.types.Material:
        m = bpy.data.materials.new(name=name)
        nt = m.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metal
        if img is not None:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = img
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
            if alpha_blend:
                nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
                if hasattr(m, "surface_render_method"):
                    m.surface_render_method = "BLENDED"
                elif hasattr(m, "blend_method"):
                    m.blend_method = "BLEND"
        else:
            bsdf.inputs["Base Color"].default_value = base_col
        if normal_img is not None:
            ntex = nt.nodes.new("ShaderNodeTexImage")
            ntex.image = normal_img
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.inputs["Strength"].default_value = normal_strength
            nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        m.use_backface_culling = not double_sided
        return m

    skin_nrm = make_skin_normal_image()
    silk_nrm = make_silk_normal_image()
    zari_nrm = make_zari_normal_image()

    mat_face = mk_pbr("SkinFace", make_zbrush_face_skin_image(abs(eye_L.x), eye_L.z, mouth_z, bindi_z, brow_z), rough=0.54, metal=0.01, normal_img=skin_nrm, normal_strength=0.05)
    mat_body = mk_pbr("SkinBody", make_body_alta_skin_image(), rough=0.50, metal=0.01, normal_img=skin_nrm, normal_strength=0.05)
    mat_eye = mk_pbr("Eye", make_eye_image(), rough=0.08, metal=0.04)
    mat_silk = mk_pbr("CrimsonSilk", make_silk_image(), rough=0.42, metal=0.08, normal_img=silk_nrm, normal_strength=0.22)
    mat_zari = mk_pbr("GoldZari", make_zari_image(), rough=0.25, metal=0.78, normal_img=zari_nrm, normal_strength=0.42)
    mat_gold = mk_pbr("TempleGold", base_col=(0.86, 0.63, 0.17, 1.0), rough=0.22, metal=0.88)
    mat_ruby = mk_pbr("RubyAccents", base_col=(0.55, 0.03, 0.08, 1.0), rough=0.14, metal=0.08)
    mat_pearl = mk_pbr("Pearls", base_col=(0.95, 0.92, 0.86, 1.0), rough=0.22, metal=0.05)
    mat_hair = mk_pbr("Hair", base_col=(0.035, 0.025, 0.035, 1.0), rough=0.48, metal=0.04)
    mat_jasmin = mk_pbr("Jasmine", base_col=(0.98, 0.96, 0.89, 1.0), rough=0.52, metal=0.01)
    mat_lash = mk_pbr("EyelashCards", make_eyelash_card_image(), rough=0.40, metal=0.02, alpha_blend=True)

    # Split Head+Neck cleanly at mid-neck (z >= 1.325) so collarbone & shoulders stay seamless on DancerBodyLimbs
    bm_full = bmesh.new()
    bm_full.from_mesh(upper_body.data)
    bm_full.faces.ensure_lookup_table()
    head_face_idx = {i for i, f in enumerate(bm_full.faces) if f.calc_center_median().z >= 1.325}
    bm_full.free()

    def _subset_mesh(src_obj: bpy.types.Object, keep_indices: set[int], new_name: str) -> bpy.types.Object:
        new_data = src_obj.data.copy()
        new_obj = bpy.data.objects.new(new_name, new_data)
        bpy.context.collection.objects.link(new_obj)
        bm_sub = bmesh.new()
        bm_sub.from_mesh(new_obj.data)
        bm_sub.faces.ensure_lookup_table()
        drop_f = [f for i, f in enumerate(bm_sub.faces) if i not in keep_indices]
        if drop_f:
            bmesh.ops.delete(bm_sub, geom=drop_f, context="FACES")
        drop_v = [v for v in bm_sub.verts if len(v.link_faces) == 0]
        if drop_v:
            bmesh.ops.delete(bm_sub, geom=drop_v, context="VERTS")
        bm_sub.to_mesh(new_obj.data)
        bm_sub.free()
        new_obj.data.update()
        return new_obj

    all_f_idx = set(range(len(upper_body.data.polygons)))
    head_mesh = _subset_mesh(upper_body, head_face_idx, "DancerHeadFace")
    body_limbs = _subset_mesh(upper_body, all_f_idx - head_face_idx, "DancerBodyLimbs")

    # Extract fitted Crimson Silk Blouse directly from body_limbs contours (+5.5mm shell over torso + upper arms)
    arm_dir_L = (BONE_POS_BLENDER["forearm_L"] - BONE_POS_BLENDER["upperArm_L"]).normalized()
    arm_dir_R = (BONE_POS_BLENDER["forearm_R"] - BONE_POS_BLENDER["upperArm_R"]).normalized()
    bm_bl = bmesh.new()
    bm_bl.from_mesh(body_limbs.data)
    bm_bl.faces.ensure_lookup_table()
    blouse_face_idx: set[int] = set()
    for i, f in enumerate(bm_bl.faces):
        c = f.calc_center_median()
        if c.z < 0.94:
            continue
        if abs(c.x) < 0.088 and c.y < 0.02:
            collar_z = 1.258 - 0.038 * max(0.0, 1.0 - (abs(c.x) / 0.088) ** 2)
            if c.z > collar_z:
                continue
        if abs(c.x) >= 0.145:
            sh = BONE_POS_BLENDER["upperArm_L"] if c.x > 0 else BONE_POS_BLENDER["upperArm_R"]
            adir = arm_dir_L if c.x > 0 else arm_dir_R
            if (c - sh).dot(adir) > 0.116:
                continue
        blouse_face_idx.add(i)
    bm_bl.free()

    blouse_mesh = _subset_mesh(body_limbs, blouse_face_idx, "Blouse_Fitted")
    bm_exp = bmesh.new()
    bm_exp.from_mesh(blouse_mesh.data)
    bmesh.ops.remove_doubles(bm_exp, verts=list(bm_exp.verts), dist=0.010)
    bmesh.ops.recalc_face_normals(bm_exp, faces=list(bm_exp.faces))
    bm_exp.normal_update()
    # Ensure outward normals on open blouse shell (never let recalc_face_normals point inward!)
    radial_dot = sum(float(v.normal.x * v.co.x + v.normal.y * v.co.y) for v in bm_exp.verts)
    if radial_dot < 0.0:
        bmesh.ops.reverse_faces(bm_exp, faces=list(bm_exp.faces))
        bm_exp.normal_update()
    # Smooth ONLY collar/cuff boundary edges (z > 1.05), never midriff waist hem
    b_edges = [e for e in bm_exp.edges if e.is_boundary]
    b_verts = list({v for e in b_edges for v in e.verts if v.co.z > 1.05})
    if b_verts:
        bmesh.ops.smooth_vert(bm_exp, verts=b_verts, factor=0.65, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm_exp.normal_update()
    # Inflate shoulders/sleeves/upper-chest (+6mm), while tapering waist/midriff inward (-3.5mm) neatly under Saree
    for v in bm_exp.verts:
        t_wa = min(1.0, max(0.0, (v.co.z - 1.05) / 0.10))
        off = (-0.0035) * (1.0 - t_wa) + 0.0060 * t_wa if abs(v.co.x) < 0.145 else 0.0060
        v.co += v.normal * off
    bmesh.ops.smooth_vert(bm_exp, verts=[v for v in bm_exp.verts if v.co.z > 1.08 or abs(v.co.x) >= 0.14], factor=0.25, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm_exp.to_mesh(blouse_mesh.data)
    bm_exp.free()
    blouse_mesh.data.update()

    # Tuck underlying bare chest/armpit skin (-6mm) inside fitted blouse while leaving collarbone intact
    bm_in = bmesh.new()
    bm_in.from_mesh(body_limbs.data)
    bm_in.normal_update()
    for v in bm_in.verts:
        c = v.co
        collar_cut = 1.258 - 0.038 * max(0.0, 1.0 - (abs(c.x) / 0.088) ** 2)
        in_collar_clear = abs(c.x) < 0.095 and c.z > (collar_cut - 0.015)
        if not in_collar_clear and c.z >= 0.96 and (abs(c.x) < 0.145 or (c - (BONE_POS_BLENDER["upperArm_L"] if c.x > 0 else BONE_POS_BLENDER["upperArm_R"])).dot(arm_dir_L if c.x > 0 else arm_dir_R) < 0.105):
            v.co -= v.normal * 0.006
    bm_in.to_mesh(body_limbs.data)
    bm_in.free()
    body_limbs.data.update()

    bpy.data.objects.remove(upper_body, do_unlink=True)
    assert len(head_mesh.data.polygons) > 1000, f"Expected head polys, got {len(head_mesh.data.polygons)}"
    assert len(body_limbs.data.polygons) > 1000, f"Expected body polys, got {len(body_limbs.data.polygons)}"
    assert len(blouse_mesh.data.polygons) > 500, f"Expected blouse polys, got {len(blouse_mesh.data.polygons)}"

    # Project clean cylindrical UVMap on DancerHeadFace & warm BodySkin + Alta UVs on BodyLimbs / Feet
    def project_head_uv(obj: bpy.types.Object) -> None:
        uv_layer = obj.data.uv_layers[0] if obj.data.uv_layers else obj.data.uv_layers.new(name="UVMap")
        pts = np.array([list(v.co) for v in obj.data.vertices], dtype=np.float64)
        for poly in obj.data.polygons:
            for li in poly.loop_indices:
                vi = obj.data.loops[li].vertex_index
                x, y, z = pts[vi]
                th = math.atan2(x, -y)
                u_v = 0.5 + th / (2.0 * math.pi)
                v_v = (z - 1.25) / 0.37
                uv_layer.data[li].uv = (float(np.clip(u_v, 0.0, 1.0)), float(np.clip(v_v, 0.0, 1.0)))
        obj.data.update()

    def project_alta_uv(obj: bpy.types.Object, x_thresh: float = 0.60, z_thresh: float = 0.05) -> None:
        uv_layer = obj.data.uv_layers[0] if obj.data.uv_layers else obj.data.uv_layers.new(name="UVMap")
        pts = np.array([list(v.co) for v in obj.data.vertices], dtype=np.float64)
        for poly in obj.data.polygons:
            for li in poly.loop_indices:
                vi = obj.data.loops[li].vertex_index
                x, y, z = pts[vi]
                is_distal = (abs(x) > x_thresh) or (z < z_thresh)
                v_bl = 0.06 if is_distal else 0.72  # bottom of Blender image (v=0) = alta dye (img row 0.78..1.0)!
                uv_layer.data[li].uv = (0.5, v_bl)
        obj.data.update()

    project_head_uv(head_mesh)
    head_mesh.data.materials.clear()
    head_mesh.data.materials.append(mat_face)

    for b_obj, xt, zt in ((body_limbs, 0.595, -9.0), (foot_L, 9.0, 0.042), (foot_R, 9.0, 0.042)):
        project_alta_uv(b_obj, x_thresh=xt, z_thresh=zt)
        b_obj.data.materials.clear()
        b_obj.data.materials.append(mat_body)

    # Project crisp planar silk UVs on ZBrush Saree & fitted Silk Blouse
    for silk_o in (saree, blouse_mesh):
        silk_o.data.materials.clear()
        silk_o.data.materials.append(mat_silk)
        uv_s = silk_o.data.uv_layers[0] if silk_o.data.uv_layers else silk_o.data.uv_layers.new(name="UVMap")
        spts = np.array([list(v.co) for v in silk_o.data.vertices], dtype=np.float64)
        for poly in silk_o.data.polygons:
            for li in poly.loop_indices:
                vi = silk_o.data.loops[li].vertex_index
                uv_s.data[li].uv = (float((spts[vi, 0] + 0.3) * 1.5 % 1.0), float((spts[vi, 2] - 0.85) * 2.5 % 1.0))

    # Build Dual UV Eyeballs
    sv_l, suv_l, sf_l = _make_uv_sphere_blender(eye_L.x, eye_L.y, eye_L.z, 0.0145, 0.0145, 0.0145)
    eye_L_obj = _create_mesh_obj("Eyeball_L", sv_l, sf_l, suv_l, mat_eye)
    sv_r, suv_r, sf_r = _make_uv_sphere_blender(eye_R.x, eye_R.y, eye_R.z, 0.0145, 0.0145, 0.0145)
    eye_R_obj = _create_mesh_obj("Eyeball_R", sv_r, sf_r, suv_r, mat_eye)

    # Build curved feathered 3D Eyelash Alpha Cards cleanly along opened upper lid rims
    lv, luv, lf = [], [], []
    for ec in (eye_L, eye_R):
        base = len(lv)
        nu_l, nv_l = 14, 3
        for ir in range(nv_l):
            rt = ir / (nv_l - 1)
            for ic in range(nu_l):
                cu = ic / (nu_l - 1)
                et = (cu * 2.0 - 1.0) * 1.02
                lx = ec.x + et * 0.0155
                lz = ec.z + 0.0072 * math.sqrt(max(0.0, 1.0 - min(0.99, et * et))) + rt * 0.0038
                ly = ec.y - 0.0165 * math.sqrt(max(0.0, 1.0 - min(0.99, et * et))) - 0.0018 - rt * 0.0048
                lv.append([lx, ly, lz])
                luv.append([cu, rt])
        for ir in range(nv_l - 1):
            for ic in range(nu_l - 1):
                a, b = base + ir * nu_l + ic, base + ir * nu_l + ic + 1
                c, d = base + (ir + 1) * nu_l + ic, base + (ir + 1) * nu_l + ic + 1
                lf.append([a, b, d, c])
    lash_obj = _create_mesh_obj("EyelashCards", np.array(lv, dtype=np.float32), np.array(lf, dtype=np.int32), np.array(luv, dtype=np.float32), mat_lash)

    # Assign crisp PBR materials across all ZBrush jewelry, pearls, jasmine, hair & braid props
    for o in bpy.data.objects:
        if o.type != "MESH" or o in (head_mesh, body_limbs, blouse_mesh, foot_L, foot_R, saree, eye_L_obj, eye_R_obj, lash_obj):
            continue
        o.data.validate(verbose=False)
        mnames = [m.name if m else "" for m in o.data.materials]
        o.data.materials.clear()
        if "Hair" in mnames or "JadaGantalu" in mnames:
            o.data.materials.append(mat_hair)
        elif "Jasmin" in mnames:
            o.data.materials.append(mat_jasmin)
        elif mnames == ["Pearls"] or all(m in ("", "Pearls") for m in mnames):
            o.data.materials.append(mat_pearl)
        elif "Gold" in mnames or "Gold.001" in mnames or "Jewels" in mnames:
            # Multi-material gold + kempu jewels + pearls props
            o.data.materials.append(mat_gold)
        else:
            o.data.materials.append(mat_gold)

    # Create 62-bone Armature & Bind Every Object Cleanly!
    arm_obj = _create_62_bone_armature()
    _bind_anatomical_body_weights(head_mesh, arm_obj)
    _bind_anatomical_body_weights(body_limbs, arm_obj)
    _bind_anatomical_body_weights(blouse_mesh, arm_obj)
    _bind_anatomical_body_weights(saree, arm_obj)
    _bind_foot_weights(foot_L, arm_obj, "L")
    _bind_foot_weights(foot_R, arm_obj, "R")
    _bind_rigid_to_bone(eye_L_obj, arm_obj, "eye_L")
    _bind_rigid_to_bone(eye_R_obj, arm_obj, "eye_R")
    _bind_rigid_to_bone(lash_obj, arm_obj, "head")
    _build_pleated_dhoti_and_visiri(arm_obj, mat_silk, mat_zari, mat_gold)

    # Gold Zari collar piping tracing the smoothed front neck scoop of Blouse_Fitted
    bm_col = bmesh.new()
    bm_col.from_mesh(blouse_mesh.data)
    front_collar = [
        v.co.copy()
        for e in bm_col.edges
        if e.is_boundary
        for v in e.verts
        if abs(v.co.x) <= 0.088 and v.co.y < 0.015 and v.co.z > 1.200
    ]
    bm_col.free()
    if len(front_collar) >= 6:
        pts_c = np.array([[p.x, p.y, p.z] for p in front_collar], dtype=np.float64)
        xs = np.linspace(-0.084, 0.084, 15)
        ring_pts = []
        for xq in xs:
            near = pts_c[np.abs(pts_c[:, 0] - xq) < 0.014]
            if len(near) == 0:
                d = np.abs(pts_c[:, 0] - xq)
                near = pts_c[np.argsort(d)[:2]]
            ym = float(np.median(near[:, 1]))
            zm = float(np.median(near[:, 2]))
            ring_pts.append(Vector((float(xq), ym - 0.001, zm)))
        cv, cuv, cf = _loft_tube_blender(ring_pts, [0.0032] * len(ring_pts), [0.0032] * len(ring_pts), nu=12, cap=True)
        collar_obj = _create_mesh_obj("Blouse_Collar_Zari", cv, cf, cuv, mat_zari)
        _bind_rigid_to_bone(collar_obj, arm_obj, "chest")

    # Center & bind braid/jhumkas/bangles/jewelry rigidly to their exact anatomical bone!
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o.parent == arm_obj:
            continue
        pts_o = np.array([list(v.co) for v in o.data.vertices], dtype=np.float64)
        cen = pts_o.mean(axis=0)
        if o.name in ("Circle.001", "Circle.002"):
            # Jhumka earrings on left (+X) & right (-X) lobes
            side = "L" if cen[0] > 0 else "R"
            _bind_rigid_to_bone(o, arm_obj, f"jhumka_{side}")
        elif o.name in ("BezierCircle.001", "BezierCircle.002", "BezierCircle.003", "BezierCircle.004"):
            # Remove bent right-wrist bangles (.001/.002) and position left wrist bangles neatly around forearm_L -> wr_L, mirror to R!
            if o.name in ("BezierCircle.001", "BezierCircle.002"):
                bpy.data.objects.remove(o, do_unlink=True)
            else:
                # Re-center bangle ring cleanly just above hand_L wrist & mirror to hand_R
                cur_c = Vector(cen.tolist())
                tgt_c = BONE_POS_BLENDER["forearm_L"].lerp(BONE_POS_BLENDER["hand_L"], 0.92)
                for v in o.data.vertices:
                    v.co = tgt_c + (v.co - cur_c) * 0.82
                o.data.update()
                o_r = bpy.data.objects.new(f"{o.name}_R", o.data.copy())
                bpy.context.collection.objects.link(o_r)
                for v in o_r.data.vertices:
                    v.co.x = -v.co.x
                o_r.data.update()
                _bind_rigid_to_bone(o_r, arm_obj, "forearm_R")
                _bind_rigid_to_bone(o, arm_obj, "forearm_L")
        elif o.name in ("Cube.001", "Torus", "Cube", "Plane.016", "Plane.017", "Plane.018", "Plane.019"):
            # Align Jadai braid & ornaments cleanly behind neck & upper back (y=+0.105)
            shift_y = 0.105 - float(np.median(pts_o[:, 1]))
            shift_x = -float(cen[0])
            _apply_matrix_verts(o, Matrix.Translation(Vector((shift_x, shift_y, 0.03))))
            z_m = float(cen[2]) + 0.03
            b_seg = "braid" if z_m > 1.32 else ("braid_1" if z_m > 1.18 else ("braid_2" if z_m > 1.04 else "braid_3"))
            _bind_rigid_to_bone(o, arm_obj, b_seg)
        elif o.name in ("Circle", "Plane.004", "Plane.005", "Plane.006", "Plane.007", "Plane.008", "Plane.009"):
            _bind_rigid_to_bone(o, arm_obj, "hips")
        elif o.name in ("Plane.010", "Plane.013", "BezierCircle.005"):
            # Trim/recenter neck choker neatly around chest/neck base
            _bind_rigid_to_bone(o, arm_obj, "chest")
        else:
            _bind_rigid_to_bone(o, arm_obj, "head")

    # Add all 52 Apple ARKit Shape Keys cleanly onto BOTH DancerHeadFace & EyelashCards!
    _add_arkit_52_shape_keys(head_mesh, lash_obj, eye_L, eye_R, mouth_z)

    # Save editable .blend project
    blend_out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    print(f"Saved editable Blender scene -> {blend_out}")

    if render_check:
        _render_check_views()

    # Export clean production studio GLB
    glb_out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(glb_out),
        export_format="GLB",
        export_yup=True,
        export_skins=True,
        export_morph=True,
        export_morph_normal=False,
        export_morph_tangent=False,
        export_tangents=False,
    )
    size_kb = glb_out.stat().st_size / 1024.0
    print(f"Exported production GLB -> {glb_out} ({size_kb:.1f} KB)")
    if glb_out.resolve() == DEFAULT_GLB.resolve():
        for target_glb in (
            ROOT / "frontend" / "public" / "models" / "natya_dancer.glb",
            ROOT / "frontend" / "dist" / "models" / "natya_dancer.glb",
        ):
            if target_glb.parent.is_dir():
                shutil.copy2(glb_out, target_glb)
                print(f"Synced studio GLB -> {target_glb}")


def main() -> None:
    import sys
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fbx", type=Path, default=DEFAULT_FBX)
    parser.add_argument("--blend", type=Path, default=DEFAULT_BLEND)
    parser.add_argument("--glb", type=Path, default=DEFAULT_GLB)
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args(argv)
    build_blender_dancer(args.fbx, args.blend, args.glb, render_check=not args.no_preview)


if __name__ == "__main__":
    main()
