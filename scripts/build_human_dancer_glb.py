"""
Build a clean, anatomically sculpted A-pose human Bharatanatyam dancer GLB
(`frontend/assets/nritya_human_dancer.glb`) with:
  - Continuous skin manifolds (head/face/neck, midriff, arms, 5-fingered hands, bare feet)
  - 5 facial Abhinaya morph targets (smile, browRaise, browFocus, blink, mouthOpen)
  - Movable 3D eyeballs (eye.L, eye.R) for Drishti eye-tracking
  - Full crimson Kanjeevaram silk costume with broad gold zari borders:
      blouse, short sleeves with gold cuffs, diagonal pallu drape, full-length
      pleated dhoti pants with gold ankle cuffs, and central pleated Visiri fan
  - Temple Kempu jewelry & hair: Kondai bun, jasmine Gajra, Surya & Chandra,
      Nethi Chutti, Jhumkas, Kasu Mala, Haram, Oddiyanam waist medallions, bangles,
      multi-row Ghungroo ankle bells, and articulated back Jadai braid
  - Explicit clean analytical skinning weights (4 weights/vertex summing to 1.0)
    with zero cross-limb contamination so joints deform cleanly with no spikes.
"""

from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
OUT_GLB = ROOT / "frontend" / "assets" / "nritya_human_dancer.glb"

# ---------------------------------------------------------------------------
# 1. Clean Symmetric A-Pose Skeleton (Y-up, +Z facing camera, +X = dancer left)
# ---------------------------------------------------------------------------
BONE_DEFS: list[tuple[str, str | None, list[float]]] = [
    ("hips", None, [0.0, 0.870, 0.0]),
    ("spine", "hips", [0.0, 1.000, 0.005]),
    ("chest", "spine", [0.0, 1.170, 0.010]),
    ("neck", "chest", [0.0, 1.335, 0.0]),
    ("head", "neck", [0.0, 1.420, 0.004]),
    ("eye_L", "head", [0.029, 1.506, 0.0715]),
    ("eye_R", "head", [-0.029, 1.506, 0.0715]),
    ("braid", "head", [0.0, 1.415, -0.068]),
    ("shoulder_L", "chest", [0.062, 1.315, 0.0]),
    ("upperArm_L", "shoulder_L", [0.158, 1.300, 0.0]),
    ("forearm_L", "upperArm_L", [0.348, 1.135, 0.005]),
    ("hand_L", "forearm_L", [0.518, 0.988, 0.010]),
    ("shoulder_R", "chest", [-0.062, 1.315, 0.0]),
    ("upperArm_R", "shoulder_R", [-0.158, 1.300, 0.0]),
    ("forearm_R", "upperArm_R", [-0.348, 1.135, 0.005]),
    ("hand_R", "forearm_R", [-0.518, 0.988, 0.010]),
    ("thigh_L", "hips", [0.095, 0.840, 0.0]),
    ("shin_L", "thigh_L", [0.095, 0.455, 0.005]),
    ("foot_L", "shin_L", [0.095, 0.075, -0.010]),
    ("thigh_R", "hips", [-0.095, 0.840, 0.0]),
    ("shin_R", "thigh_R", [-0.095, 0.455, 0.005]),
    ("foot_R", "shin_R", [-0.095, 0.075, -0.010]),
]


def _add_finger_bones() -> None:
    """Append 15 articulated finger bones per hand along the A-pose palm frame."""
    for side_tag, sx in (("L", 1.0), ("R", -1.0)):
        parent_hand = f"hand_{side_tag}"
        wrist = np.array([sx * 0.518, 0.988, 0.010], dtype=float)
        elbow = np.array([sx * 0.348, 1.135, 0.005], dtype=float)
        fwd = wrist - elbow
        fwd /= np.linalg.norm(fwd)
        palm_norm = np.array([0.0, 0.0, 1.0], dtype=float)  # +Z front of palm in A-pose
        lat = np.cross(palm_norm, fwd)
        lat /= np.linalg.norm(lat)
        if sx < 0:
            lat = -lat  # +lat points toward thumb (+Z/+Y side), -lat toward pinky
        # Place thumb + 4 fingers cleanly
        finger_specs = [
            ("thumb", 0.026, 0.022, [0.024, 0.020, 0.018], 0.42),
            ("index", 0.068, 0.016, [0.026, 0.019, 0.015], 0.06),
            ("middle", 0.072, 0.005, [0.029, 0.021, 0.016], 0.00),
            ("ring", 0.069, -0.007, [0.026, 0.019, 0.015], -0.05),
            ("pinky", 0.064, -0.019, [0.021, 0.016, 0.013], -0.12),
        ]
        for fname, base_f, base_l, seg_lens, splay in finger_specs:
            fdir = fwd * math.cos(splay) + lat * math.sin(splay)
            fdir /= np.linalg.norm(fdir)
            cur = wrist + fwd * base_f + lat * base_l + palm_norm * (0.004 if fname == "thumb" else 0.0)
            prev_bone = parent_hand
            for j, slen in enumerate(seg_lens, start=1):
                bname = f"{fname}{j}_{side_tag}"
                BONE_DEFS.append((bname, prev_bone, [round(float(x), 5) for x in cur]))
                cur = cur + fdir * slen
                prev_bone = bname


_add_finger_bones()
BONE_INDEX = {name: i for i, (name, _, _) in enumerate(BONE_DEFS)}


# ---------------------------------------------------------------------------
# 2. High-Resolution Procedural Textures (embedded PNGs)
# ---------------------------------------------------------------------------
def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def make_skin_face_texture(w: int = 1024, h: int = 1024) -> bytes:
    """
    Paint realistic warm Indian skin + Bharatanatyam facial makeup directly in
    cylindrical face UV space: u = 0.5 + theta/(2*pi), v = (1.620 - y)/0.340.
    """
    arr = np.zeros((h, w, 3), dtype=np.float32)
    # Warm radiant golden-honey studio complexion (matches Arangetram stage lighting)
    arr[:, :] = np.array([228.0, 178.0, 142.0], dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = yy / h
    theta = (u - 0.5) * (2.0 * math.pi)
    y = 1.620 - v * 0.375

    # Soft luminance on forehead, nose bridge & cheeks for lifelike photography clarity
    forehead_hi = np.exp(-((theta) / 0.34) ** 2) * np.exp(-((y - 1.548) / 0.026) ** 2) * 0.05
    nose_hi = np.exp(-((theta) / 0.065) ** 2) * np.exp(-((y - 1.490) / 0.025) ** 2) * 0.06
    arr *= (1.0 + forehead_hi[:, :, None] + nose_hi[:, :, None])

    # Warm peach-rose cheek blush
    for sx in (-1.0, 1.0):
        d_cheek = ((theta - sx * 0.44) / 0.22) ** 2 + ((y - 1.480) / 0.025) ** 2
        blush = np.exp(-d_cheek * 1.3) * 0.22
        arr[:, :, 0] = arr[:, :, 0] * (1 - blush) + 228.0 * blush
        arr[:, :, 1] = arr[:, :, 1] * (1 - blush) + 126.0 * blush
        arr[:, :, 2] = arr[:, :, 2] * (1 - blush) + 110.0 * blush

    # Subtle gentle jawline & sub-chin contour (avoid harsh dark band)
    jaw_shad = np.exp(-((np.abs(theta) - 0.90) / 0.35) ** 2) * np.exp(-((y - 1.425) / 0.045) ** 2) * 0.06
    chin_shad = np.exp(-((theta) / 0.65) ** 2) * np.exp(-((y - 1.390) / 0.024) ** 2) * 0.06
    arr *= (1.0 - jaw_shad[:, :, None] - chin_shad[:, :, None])

    # Classic Bharatanatyam arched kohl eyebrows positioned cleanly above eyes (y ~ 1.527)
    for sx in (-1.0, 1.0):
        t_rel = (theta * sx - 0.345) / 0.195
        brow_y = 1.527 + 0.0068 * (1.0 - t_rel ** 2) - 0.0020 * np.maximum(0.0, t_rel)
        brow_mask = np.exp(-((y - brow_y) / 0.0024) ** 2) * np.exp(-np.maximum(0.0, np.abs(t_rel) - 0.88) ** 2 / 0.04)
        brow_mask = np.clip(brow_mask * 0.92, 0.0, 1.0)
        arr = arr * (1.0 - brow_mask[:, :, None]) + np.array([24.0, 16.0, 18.0]) * brow_mask[:, :, None]

    # Delicate kohl eyeliner (Kaajal) hugging open almond eye aperture
    for sx in (-1.0, 1.0):
        et = (theta * sx - 0.365) / 0.205
        ey = y - 1.506
        up_curve = 0.0080 * np.sqrt(np.clip(1.0 - et ** 2, 0.0, 1.0)) + 0.0024 * np.maximum(0.0, et - 0.55)
        up_mask = np.exp(-((ey - up_curve) / 0.0020) ** 2) * np.exp(-np.maximum(0.0, np.abs(et) - 1.12) ** 2 / 0.03)
        lo_curve = -0.0060 * np.sqrt(np.clip(1.0 - et ** 2, 0.0, 1.0))
        lo_mask = np.exp(-((ey - lo_curve) / 0.0015) ** 2) * np.exp(-np.maximum(0.0, np.abs(et) - 0.96) ** 2 / 0.03)
        kohl = np.clip(np.maximum(up_mask * 0.94, lo_mask * 0.82), 0.0, 1.0)
        arr = arr * (1.0 - kohl[:, :, None]) + np.array([14.0, 10.0, 14.0]) * kohl[:, :, None]

    # Full expressive kumkum-rose stage lips with gentle smile curve
    lt = theta / 0.265
    in_mouth_x = np.exp(-np.maximum(0.0, np.abs(lt) - 0.84) ** 2 / 0.04)
    cupid = 0.0022 * np.cos(lt * math.pi * 2.0) * (np.abs(lt) < 0.7)
    upper_y = 1.4435 + 0.0052 * np.clip(1.0 - lt ** 2, 0.0, 1.0) - cupid
    lower_y = 1.4335 - 0.0076 * np.clip(1.0 - lt ** 2, 0.0, 1.0)
    lip_upper = ((y <= upper_y) & (y >= 1.4385)) * in_mouth_x
    lip_lower = ((y < 1.4385) & (y >= lower_y)) * in_mouth_x
    lip_mask = np.clip(np.maximum(lip_upper, lip_lower), 0.0, 1.0)
    seam = np.exp(-((y - 1.4385) / 0.0010) ** 2) * in_mouth_x * 0.55
    arr = arr * (1.0 - lip_mask[:, :, None] * 0.88) + np.array([192.0, 38.0, 54.0]) * (lip_mask[:, :, None] * 0.88)
    arr = arr * (1.0 - seam[:, :, None]) + np.array([112.0, 20.0, 28.0]) * seam[:, :, None]

    # Traditional maroon Kumkum Bindi + crisp gold accent
    d_bindi = (theta / 0.056) ** 2 + ((y - 1.534) / 0.0056) ** 2
    b_mask = np.clip(np.exp(-d_bindi ** 2 * 1.8), 0.0, 1.0)
    arr = arr * (1.0 - b_mask[:, :, None]) + np.array([196.0, 16.0, 26.0]) * b_mask[:, :, None]
    d_bdot = (theta / 0.017) ** 2 + ((y - 1.534) / 0.0018) ** 2
    bd_mask = np.clip(np.exp(-d_bdot ** 2 * 2.0), 0.0, 1.0)
    arr = arr * (1.0 - bd_mask[:, :, None]) + np.array([250.0, 218.0, 128.0]) * bd_mask[:, :, None]

    # Tiny delicate gold Mukkuthi (nose stud)
    d_nose_stud = ((theta - 0.145) / 0.014) ** 2 + ((y - 1.471) / 0.0018) ** 2
    ns_mask = np.clip(np.exp(-d_nose_stud ** 2 * 2.0), 0.0, 1.0)
    arr = arr * (1.0 - ns_mask[:, :, None]) + np.array([252.0, 228.0, 152.0]) * ns_mask[:, :, None]

    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
    return _png_bytes(img)


def make_skin_face_normal_map(w: int = 1024, h: int = 1024) -> bytes:
    """Silky smooth anatomical normal-map relief (eyelid crease & lip contour, zero speckle)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = yy / h
    theta = (u - 0.5) * (2.0 * math.pi)
    y = 1.620 - v * 0.375

    height_map = np.zeros((h, w), dtype=np.float32)
    for sx in (-1.0, 1.0):
        height_map -= 0.35 * np.exp(-(((theta * sx - 0.36) / 0.17) ** 2)) * np.exp(-(((y - 1.516) / 0.0032) ** 2))
    height_map += 0.25 * np.exp(-((theta / 0.25) ** 2)) * np.exp(-(((y - 1.434) / 0.0045) ** 2))
    dy, dx = np.gradient(height_map)
    n_x = np.clip(-dx * 0.30 * 127.0 + 128.0, 0, 255)
    n_y = np.clip(-dy * 0.30 * 127.0 + 128.0, 0, 255)
    n_z = np.full_like(n_x, 250.0)
    nrm = np.stack([n_x, n_y, n_z], axis=-1).astype(np.uint8)
    img = Image.fromarray(nrm, mode="RGB").filter(ImageFilter.GaussianBlur(radius=1.8))
    return _png_bytes(img)


def make_skin_body_texture(w: int = 512, h: int = 512) -> bytes:
    """Warm honey-peach skin tone matching face cleanly with Alta red gradient on palms/soles."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array([228.0, 178.0, 142.0], dtype=np.float32)
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    u = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    sheen = 1.0 - 0.03 * np.abs(np.cos(u * math.pi * 2.0))
    arr *= sheen[:, :, None]
    alta = np.clip((v - 0.80) / 0.14, 0.0, 1.0)
    arr[:, :, 0] = arr[:, :, 0] * (1 - alta * 0.86) + 190.0 * (alta * 0.86)
    arr[:, :, 1] = arr[:, :, 1] * (1 - alta * 0.86) + 30.0 * (alta * 0.86)
    arr[:, :, 2] = arr[:, :, 2] * (1 - alta * 0.86) + 36.0 * (alta * 0.86)
    return _png_bytes(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB"))


def make_eye_texture(w: int = 512, h: int = 512) -> bytes:
    """Realistic eyeball texture centered at +Z (theta=0, u=0.5, v=0.5)."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array([244.0, 240.0, 234.0], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = yy / h
    # Front of sphere mapped around (u=0.5, v=0.5)
    dx = (u - 0.5) * 2.0
    dy = (v - 0.5) * 2.0
    r = np.sqrt(dx * dx + dy * dy)
    # Soft limbal ring + larger expressive dark warm-brown iris + crisp pupil + catchlight
    iris_r = 0.29
    pupil_r = 0.13
    angle = np.arctan2(dy, dx)
    radial_tex = 0.85 + 0.15 * np.sin(angle * 28.0)
    in_iris = r < iris_r
    limbal = np.exp(-((r - iris_r) / 0.022) ** 2)
    arr[in_iris] = np.array([62.0, 34.0, 22.0]) * radial_tex[in_iris, None]
    arr = arr * (1 - limbal[:, :, None] * 0.6) + np.array([22.0, 14.0, 14.0]) * (limbal[:, :, None] * 0.6)
    in_pupil = r < pupil_r
    arr[in_pupil] = np.array([12.0, 9.0, 12.0])
    # Specular catchlight dot
    d_glint = ((dx - 0.065) / 0.032) ** 2 + ((dy + 0.065) / 0.032) ** 2
    glint = np.exp(-d_glint * 2.0)
    arr = arr * (1 - glint[:, :, None]) + np.array([255.0, 252.0, 245.0]) * glint[:, :, None]
    return _png_bytes(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB"))


def make_silk_texture(w: int = 512, h: int = 512) -> bytes:
    """Deep Kanjeevaram crimson silk weave (matching Srija Ramakrishna costume) with zari shimmer."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array([148.0, 16.0, 30.0], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    weave = 0.93 + 0.07 * np.sin(xx * 1.15) * np.cos(yy * 1.15)
    drape = 0.96 + 0.04 * np.sin(yy * 0.11 + xx * 0.04)
    gold_thread = np.exp(-((np.sin(yy * 0.22)) ** 2) * 20.0) * 0.12
    arr *= (weave * drape)[:, :, None]
    arr[:, :, 0] = arr[:, :, 0] * (1 - gold_thread) + 216.0 * gold_thread
    arr[:, :, 1] = arr[:, :, 1] * (1 - gold_thread) + 158.0 * gold_thread
    arr[:, :, 2] = arr[:, :, 2] * (1 - gold_thread) + 62.0 * gold_thread
    return _png_bytes(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB"))


def make_silk_normal_map(w: int = 512, h: int = 512) -> bytes:
    """Tangent-space mulberry silk weave & soft fold normal map."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    hmap = 0.35 * np.sin(xx * 1.15) * np.cos(yy * 1.15) + 0.55 * np.sin(yy * 0.14 + xx * 0.05)
    dy, dx = np.gradient(hmap)
    n_x = np.clip(-dx * 0.48 * 127.0 + 128.0, 0, 255)
    n_y = np.clip(-dy * 0.48 * 127.0 + 128.0, 0, 255)
    n_z = np.full_like(n_x, 242.0)
    return _png_bytes(Image.fromarray(np.stack([n_x, n_y, n_z], axis=-1).astype(np.uint8), mode="RGB"))


def make_zari_texture(w: int = 512, h: int = 512) -> bytes:
    """Rich metallic antique Gold Zari weave with crimson temple motif stripes."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array([224.0, 174.0, 74.0], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = yy / h
    diamond = np.sin(xx * 0.24) * np.sin(yy * 0.24)
    arr *= (0.90 + 0.10 * diamond)[:, :, None]
    # Narrow crimson border lines at top/bottom of zari strip
    stripe = (np.abs(v - 0.12) < 0.025) | (np.abs(v - 0.88) < 0.025)
    arr[stripe] = np.array([138.0, 14.0, 24.0], dtype=np.float32)
    return _png_bytes(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB"))


def make_jewelry_texture(w: int = 256, h: int = 256) -> bytes:
    """22K South Indian temple gold Kempu texture."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array([238.0, 188.0, 78.0], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    filigree = 0.88 + 0.12 * np.sin(xx * 0.4) * np.sin(yy * 0.4)
    arr *= filigree[:, :, None]
    return _png_bytes(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB"))


# ---------------------------------------------------------------------------
# 3. Mesh Primitives Accumulation & Skinning Helpers
# ---------------------------------------------------------------------------
class MeshPart:
    def __init__(self, name: str, material_idx: int, has_morphs: bool = False) -> None:
        self.name = name
        self.material_idx = material_idx
        self.has_morphs = has_morphs
        self.positions: list[np.ndarray] = []
        self.uvs: list[np.ndarray] = []
        self.joints: list[np.ndarray] = []
        self.weights: list[np.ndarray] = []
        self.indices: list[np.ndarray] = []
        self.morph_deltas: list[list[np.ndarray]] = [[], [], [], [], []] if has_morphs else []
        self.v_offset = 0

    def add(
        self,
        pos: np.ndarray,
        uv: np.ndarray,
        jnt: np.ndarray,
        wgt: np.ndarray,
        tri: np.ndarray,
        morphs: list[np.ndarray] | None = None,
    ) -> None:
        n = len(pos)
        assert len(uv) == n and len(jnt) == n and len(wgt) == n
        # Normalize weights safely
        w_sum = np.sum(wgt, axis=1, keepdims=True)
        wgt = np.where(w_sum > 1e-6, wgt / np.maximum(w_sum, 1e-6), np.array([[1.0, 0.0, 0.0, 0.0]]))
        self.positions.append(pos.astype(np.float32))
        self.uvs.append(uv.astype(np.float32))
        self.joints.append(jnt.astype(np.uint16))
        self.weights.append(wgt.astype(np.float32))
        self.indices.append((tri + self.v_offset).astype(np.uint32))
        if self.has_morphs:
            for k in range(5):
                d = morphs[k] if (morphs is not None and k < len(morphs)) else np.zeros((n, 3), dtype=np.float32)
                self.morph_deltas[k].append(d.astype(np.float32))
        self.v_offset += n

    def finalize(self) -> dict[str, Any]:
        pos = np.vstack(self.positions)
        uv = np.vstack(self.uvs)
        jnt = np.vstack(self.joints)
        wgt = np.vstack(self.weights)
        tri = np.concatenate(self.indices)
        norms = compute_vertex_normals(pos, tri)
        morphs = [np.vstack(m) for m in self.morph_deltas] if self.has_morphs else []
        return {
            "name": self.name,
            "material": self.material_idx,
            "positions": pos,
            "normals": norms,
            "uvs": uv,
            "joints": jnt,
            "weights": wgt,
            "indices": tri,
            "morphs": morphs,
        }


def compute_vertex_normals(pos: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted vertex normals."""
    norms = np.zeros_like(pos, dtype=np.float32)
    t = tri.reshape(-1, 3)
    v0 = pos[t[:, 0]]
    v1 = pos[t[:, 1]]
    v2 = pos[t[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(norms, t[:, 0], fn)
    np.add.at(norms, t[:, 1], fn)
    np.add.at(norms, t[:, 2], fn)
    lens = np.linalg.norm(norms, axis=1, keepdims=True)
    norms = np.where(lens > 1e-8, norms / np.maximum(lens, 1e-8), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    return norms


def _rigid_weights(n: int, bone_name: str) -> tuple[np.ndarray, np.ndarray]:
    b = BONE_INDEX[bone_name]
    j = np.zeros((n, 4), dtype=np.uint16)
    j[:, 0] = b
    w = np.zeros((n, 4), dtype=np.float32)
    w[:, 0] = 1.0
    return j, w


def _grid_triangles(nu: int, nv: int, wrap_u: bool = True) -> np.ndarray:
    tris = []
    u_lim = nu if wrap_u else nu - 1
    for iv in range(nv - 1):
        for iu in range(u_lim):
            iu_next = (iu + 1) % nu
            a = iv * nu + iu
            b = iv * nu + iu_next
            c = (iv + 1) * nu + iu
            d = (iv + 1) * nu + iu_next
            tris.extend([a, c, b, b, c, d])
    return np.array(tris, dtype=np.uint32)


def _uv_sphere(center: list[float], rx: float, ry: float, rz: float, bone_name: str, nu: int = 20, nv: int = 14) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cx, cy, cz = center
    verts = []
    uvs = []
    for iv in range(nv):
        phi = (iv / (nv - 1)) * math.pi  # 0 (top +Y) -> pi (bottom -Y)
        sp, cp = math.sin(phi), math.cos(phi)
        for iu in range(nu):
            theta = ((iu / nu) - 0.5) * 2.0 * math.pi  # theta=0 -> +Z
            st, ct = math.sin(theta), math.cos(theta)
            verts.append([cx + rx * sp * st, cy + ry * cp, cz + rz * sp * ct])
            uvs.append([iu / nu, iv / (nv - 1)])
    pos = np.array(verts, dtype=np.float32)
    uv = np.array(uvs, dtype=np.float32)
    j, w = _rigid_weights(len(pos), bone_name)
    tri = _grid_triangles(nu, nv, wrap_u=True)
    return pos, uv, j, w, tri


def _loft_chain(
    points: list[np.ndarray],
    radii_x: list[float],
    radii_z: list[float],
    bone_weights_per_ring: list[list[tuple[str, float]]],
    v_range: tuple[float, float] = (0.0, 0.7),
    nu: int = 24,
    pleat_amp: float = 0.0,
    pleat_freq: int = 0,
    cap_start: bool = False,
    cap_end: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loft a smooth anatomical tube along a 3D spine with elliptical cross-sections and smooth bone weights."""
    nv = len(points)
    verts = []
    uvs = []
    jnts = []
    wgts = []
    prev_fwd = None
    for iv in range(nv):
        p = np.asarray(points[iv], dtype=float)
        if iv == 0:
            tang = np.asarray(points[1], dtype=float) - p
        elif iv == nv - 1:
            tang = p - np.asarray(points[nv - 2], dtype=float)
        else:
            tang = np.asarray(points[iv + 1], dtype=float) - np.asarray(points[iv - 1], dtype=float)
        tang /= max(np.linalg.norm(tang), 1e-8)

        # Stable frame: pick reference non-collinear with tang
        ref = np.array([0.0, 0.0, 1.0]) if abs(tang[2]) < 0.92 else np.array([1.0, 0.0, 0.0])
        if prev_fwd is not None and abs(np.dot(prev_fwd, tang)) < 0.95:
            ref = prev_fwd
        right = np.cross(tang, ref)
        right /= max(np.linalg.norm(right), 1e-8)
        fwd = np.cross(right, tang)
        fwd /= max(np.linalg.norm(fwd), 1e-8)
        prev_fwd = fwd

        v_coord = v_range[0] + (iv / max(nv - 1, 1)) * (v_range[1] - v_range[0])
        bw = bone_weights_per_ring[iv]
        jr = np.zeros(4, dtype=np.uint16)
        wr = np.zeros(4, dtype=np.float32)
        for k, (bn, bw_val) in enumerate(bw[:4]):
            jr[k] = BONE_INDEX[bn]
            wr[k] = bw_val

        for iu in range(nu):
            ang = (iu / nu) * 2.0 * math.pi
            pleat = 1.0 + (pleat_amp * math.sin(pleat_freq * ang) if pleat_freq else 0.0)
            pt = p + right * (radii_x[iv] * pleat * math.cos(ang)) + fwd * (radii_z[iv] * pleat * math.sin(ang))
            verts.append(pt)
            uvs.append([iu / nu, v_coord])
            jnts.append(jr)
            wgts.append(wr)

    tri_list = [_grid_triangles(nu, nv, wrap_u=True)]
    if cap_start:
        c_idx = len(verts)
        verts.append(np.asarray(points[0], dtype=float))
        uvs.append([0.5, v_range[0]])
        jnts.append(jnts[0])
        wgts.append(wgts[0])
        cap_t = []
        for iu in range(nu):
            cap_t.extend([c_idx, (iu + 1) % nu, iu])
        tri_list.append(np.array(cap_t, dtype=np.uint32))
    if cap_end:
        c_idx = len(verts)
        base = (nv - 1) * nu
        verts.append(np.asarray(points[-1], dtype=float))
        uvs.append([0.5, v_range[1]])
        jnts.append(jnts[base])
        wgts.append(wgts[base])
        cap_t = []
        for iu in range(nu):
            cap_t.extend([c_idx, base + iu, base + ((iu + 1) % nu)])
        tri_list.append(np.array(cap_t, dtype=np.uint32))

    return (
        np.array(verts, dtype=np.float32),
        np.array(uvs, dtype=np.float32),
        np.array(jnts, dtype=np.uint16),
        np.array(wgts, dtype=np.float32),
        np.concatenate(tri_list),
    )


# ---------------------------------------------------------------------------
# 4. Sculpted Human Head & Face + 5 Abhinaya Morph Targets
# ---------------------------------------------------------------------------
def build_head_and_neck(skin_face_part: MeshPart) -> None:
    nu, nv = 112, 100
    y_min, y_max = 1.245, 1.620
    verts = np.zeros((nv * nu, 3), dtype=np.float32)
    uvs = np.zeros((nv * nu, 2), dtype=np.float32)
    jnts = np.zeros((nv * nu, 4), dtype=np.uint16)
    wgts = np.zeros((nv * nu, 4), dtype=np.float32)
    morphs = [np.zeros((nv * nu, 3), dtype=np.float32) for _ in range(5)]

    b_chest = BONE_INDEX["chest"]
    b_neck = BONE_INDEX["neck"]
    b_head = BONE_INDEX["head"]

    for iv in range(nv):
        # v_t = 0 at top crown (y=1.620), 1 at neck base (y=1.325)
        v_t = iv / (nv - 1)
        y = y_max - v_t * (y_max - y_min)

        # Base C1-continuous radial profile along Y (crown -> forehead -> face -> chin -> neck -> clavicle)
        if y >= 1.404:
            h_norm = np.clip((y - 1.508) / 0.112, -1.0, 1.0)
            dome = math.sqrt(max(1e-5, 1.0 - h_norm * h_norm))
            rx_head = 0.075 * dome
            rz_head = 0.090 * dome
            zc_head = 0.004
            if y < 1.486:
                jaw_t = (1.486 - y) / 0.082
                jaw_s = 0.5 * (1.0 - math.cos(math.pi * jaw_t))
                rx_base = rx_head * (1.0 - jaw_s) + 0.046 * jaw_s
                rz_base = rz_head * (1.0 - jaw_s) + 0.047 * jaw_s
                z_center = zc_head * (1.0 - jaw_s) + (-0.002) * jaw_s
            else:
                rx_base = rx_head
                rz_base = rz_head
                z_center = zc_head
        else:
            # Matches (0.046, 0.047, -0.002) at y=1.404 seamlessly down to clavicle base
            n_t = (1.404 - y) / 0.159
            rx_base = 0.046 + 0.088 * (n_t ** 1.75)
            rz_base = 0.047 + 0.044 * (n_t ** 1.45)
            z_center = -0.002 + 0.008 * n_t

        # Smooth cubic skinning weights along head -> neck -> chest (zero pinch at any pitch)
        if y >= 1.425:
            jw = [(b_head, 1.0)]
        elif y >= 1.335:
            u_s = (y - 1.335) / 0.090
            t = u_s * u_s * (3.0 - 2.0 * u_s)
            jw = [(b_head, t), (b_neck, 1.0 - t)]
        elif y >= 1.255:
            u_s = (y - 1.255) / 0.080
            t = u_s * u_s * (3.0 - 2.0 * u_s)
            jw = [(b_neck, t), (b_chest, 1.0 - t)]
        else:
            jw = [(b_chest, 1.0)]

        for iu in range(nu):
            idx = iv * nu + iu
            u = iu / nu
            theta = (u - 0.5) * 2.0 * math.pi  # theta=0 is +Z front
            st, ct = math.sin(theta), math.cos(theta)

            x = rx_base * st
            z = z_center + rz_base * ct

            # Sculpt facial features on the front face (ct > 0.15 and y > 1.395)
            if ct > 0.1 and y > 1.395:
                front_w = min(1.0, (ct - 0.1) / 0.45)

                # 1. Soft cheekbones & cheek fullness
                for sx in (-1.0, 1.0):
                    d_cb = ((x - sx * 0.040) / 0.022) ** 2 + ((y - 1.482) / 0.020) ** 2
                    z += 0.0055 * math.exp(-d_cb) * front_w

                # 2. Nose bridge & delicate tip + alar wings
                d_bridge = (x / 0.0075) ** 2 + np.maximum(0.0, np.abs(y - 1.492) - 0.022) ** 2 / (0.010 ** 2)
                z += 0.0145 * math.exp(-d_bridge) * front_w
                d_tip = (x / 0.009) ** 2 + ((y - 1.472) / 0.0085) ** 2
                z += 0.0085 * math.exp(-d_tip) * front_w
                for sx in (-1.0, 1.0):
                    d_wing = ((x - sx * 0.0105) / 0.0055) ** 2 + ((y - 1.468) / 0.0055) ** 2
                    z += 0.0045 * math.exp(-d_wing) * front_w

                # 3. Recessed eye sockets + sculpted almond eyelid opening + blink morph
                for sx in (-1.0, 1.0):
                    dx_e = x - sx * 0.029
                    dy_e = y - 1.506
                    r_sock = (dx_e / 0.020) ** 2 + (dy_e / 0.015) ** 2
                    z -= 0.0020 * math.exp(-r_sock * 1.1) * front_w
                    # Almond eyelid contour framing the 3D eyeball (centered at z=0.0715, r=0.0135 -> front 0.0850)
                    et = dx_e / 0.0165
                    up_lim = 0.0086 * math.sqrt(max(0.0, 1.0 - et * et))
                    lo_lim = -0.0064 * math.sqrt(max(0.0, 1.0 - et * et))
                    if abs(et) < 1.10:
                        if lo_lim < dy_e < up_lim:
                            # Push skin cleanly behind eyeball back-hemisphere so 3D sclera+iris are 100% unobstructed
                            z = min(z, 0.064)
                        rim_d = min(abs(dy_e - up_lim), abs(dy_e - lo_lim))
                        z += 0.0050 * math.exp(-(rim_d / 0.0026) ** 2) * front_w

                        # Morph 3: blink (upper lid lowers over eye & moves forward in front of 0.085)
                        if dy_e >= lo_lim - 0.001:
                            lid_w = math.exp(-((dy_e - up_lim) / 0.0048) ** 2) * (1.0 - min(1.0, abs(et) / 1.08))
                            morphs[3][idx, 1] -= 0.0105 * lid_w
                            morphs[3][idx, 2] += 0.0110 * lid_w

                    # Morph 1 (browRaise) & Morph 2 (browFocus)
                    d_brow = (dx_e / 0.018) ** 2 + ((y - 1.522) / 0.011) ** 2
                    bw_m = math.exp(-d_brow) * front_w
                    morphs[1][idx, 1] += 0.0042 * bw_m
                    inner_w = math.exp(-((x - sx * 0.014) / 0.010) ** 2) * math.exp(-((y - 1.520) / 0.010) ** 2)
                    morphs[2][idx, 1] -= 0.0032 * inner_w
                    morphs[2][idx, 0] -= sx * 0.0022 * inner_w

                # 4. Sculpted Cupid's bow lips + subtle chin cleft
                lt = x / 0.022
                if abs(lt) < 1.35:
                    l_env = math.exp(-max(0.0, abs(lt) - 0.8) ** 2 / 0.08)
                    cupid = 0.0015 * math.cos(lt * math.pi * 2.0) * (abs(lt) < 0.7)
                    d_up_lip = ((y - (1.4415 - cupid)) / 0.0032) ** 2
                    d_lo_lip = ((y - 1.4345) / 0.0038) ** 2
                    d_seam = ((y - 1.4382) / 0.0012) ** 2
                    z += (0.0068 * math.exp(-d_up_lip) + 0.0076 * math.exp(-d_lo_lip) - 0.0042 * math.exp(-d_seam)) * l_env * front_w

                    # Morph 0: smile (lift lip corners + cheeks)
                    corner = max(0.0, (abs(lt) - 0.35) / 0.85) * l_env * math.exp(-((y - 1.438) / 0.014) ** 2)
                    morphs[0][idx, 0] += math.copysign(0.0032 * corner, x)
                    morphs[0][idx, 1] += 0.0048 * corner
                    morphs[0][idx, 2] -= 0.0022 * corner
                    # Morph 4: mouthOpen (lower lip & chin drop slightly)
                    lower_drop = math.exp(-((y - 1.425) / 0.018) ** 2) * l_env
                    morphs[4][idx, 1] -= 0.0055 * lower_drop

                # Chin softness
                d_chin = (x / 0.018) ** 2 + ((y - 1.410) / 0.012) ** 2
                z += 0.0055 * math.exp(-d_chin) * front_w

            verts[idx] = [x, y, z]
            uvs[idx] = [u, v_t]
            for k, (bi, bw) in enumerate(jw[:4]):
                jnts[idx, k] = bi
                wgts[idx, k] = bw

    tri = _grid_triangles(nu, nv, wrap_u=True)
    skin_face_part.add(verts, uvs, jnts, wgts, tri, morphs=morphs)


# ---------------------------------------------------------------------------
# 5. Build Full Body, Silk Costume, Jewelry & Hair
# ---------------------------------------------------------------------------
def build_all_parts() -> list[dict[str, Any]]:
    skin_face = MeshPart("HumanFaceAndNeck", material_idx=0, has_morphs=True)
    skin_body = MeshPart("HumanBody", material_idx=1)
    eyeballs = MeshPart("Eyeballs", material_idx=2)
    silk = MeshPart("CrimsonSilk", material_idx=3)
    zari = MeshPart("GoldZari", material_idx=4)
    gold = MeshPart("TempleJewelry", material_idx=5)
    hair = MeshPart("Hair", material_idx=6)
    jasmine = MeshPart("JasmineGajra", material_idx=7)
    ruby = MeshPart("RubyAccents", material_idx=8)

    # A. Face, Neck & 3D Eyeballs & Ears
    build_head_and_neck(skin_face)
    for side in ("L", "R"):
        sx = 1.0 if side == "L" else -1.0
        eyeballs.add(*_uv_sphere([sx * 0.029, 1.506, 0.0715], 0.0135, 0.0135, 0.0135, f"eye_{side}", nu=24, nv=18))
        skin_body.add(*_uv_sphere([sx * 0.071, 1.498, 0.002], 0.009, 0.020, 0.012, "head", nu=12, nv=10))

    # B. Bare Midriff & Upper Torso Foundation (waist y=0.88..1.055)
    midriff_pts = [np.array([0.0, y, 0.004]) for y in np.linspace(0.875, 1.065, 8)]
    midriff_rx = [0.132, 0.122, 0.112, 0.106, 0.107, 0.112, 0.119, 0.126]
    midriff_rz = [0.095, 0.088, 0.081, 0.077, 0.078, 0.082, 0.087, 0.092]
    midriff_bw = []
    for y in np.linspace(0.875, 1.065, 8):
        if y < 0.96:
            t = (y - 0.875) / 0.085
            midriff_bw.append([("spine", t), ("hips", 1.0 - t)])
        else:
            t = (y - 0.96) / 0.105
            midriff_bw.append([("chest", t), ("spine", 1.0 - t)])
    skin_body.add(*_loft_chain(midriff_pts, midriff_rx, midriff_rz, midriff_bw, v_range=(0.1, 0.5), nu=28))

    # C. Crimson Silk Blouse (y=1.045..1.318) with scooped oval front neckline exposing natural clavicle skin
    blouse_ys = np.linspace(1.045, 1.316, 11)
    blouse_pts = [np.array([0.0, y, 0.008 + 0.009 * math.sin((y - 1.045) * 9.0)]) for y in blouse_ys]
    blouse_rx = [0.125, 0.129, 0.137, 0.144, 0.148, 0.147, 0.151, 0.161, 0.168, 0.158, 0.118]
    blouse_rz = [0.090, 0.094, 0.102, 0.114, 0.120, 0.117, 0.108, 0.100, 0.092, 0.082, 0.068]
    blouse_bw = []
    for y in blouse_ys:
        t = np.clip((y - 1.045) / 0.14, 0.0, 1.0)
        blouse_bw.append([("chest", float(t)), ("spine", float(1.0 - t))])
    bv, buv, bj, bw, btri = _loft_chain(blouse_pts, blouse_rx, blouse_rz, blouse_bw, v_range=(0.0, 1.0), nu=40, cap_end=False)
    # Scoop top front neckline gracefully down toward y=1.260 at front center (z > 0) so neck & Kasu Mala rest cleanly on skin!
    scoop_verts = bv.copy()
    for vi in range(len(scoop_verts)):
        vx, vy, vz = scoop_verts[vi]
        if vy > 1.250 and vz > 0.01:
            top_w = np.clip((vy - 1.250) / 0.066, 0.0, 1.0) ** 1.3
            front_c = max(0.0, 1.0 - (abs(vx) / 0.092) ** 2)
            scoop_verts[vi, 1] -= 0.048 * top_w * front_c
    silk.add(scoop_verts, buv, bj, bw, btri)

    # Gold Zari blouse waist hem & curved front neckline border following scoop cleanly
    zari.add(*_loft_chain(
        [np.array([0.0, 1.042, 0.007]), np.array([0.0, 1.062, 0.008])],
        [0.127, 0.129], [0.092, 0.094],
        [[("spine", 0.7), ("chest", 0.3)], [("spine", 0.6), ("chest", 0.4)]],
        nu=28,
    ))
    neck_border_pts = []
    for k in range(25):
        ang = ((k / 24.0) - 0.5) * math.pi * 1.15
        nx = math.sin(ang) * 0.114
        front_c = max(0.0, 1.0 - (abs(nx) / 0.095) ** 2)
        ny = 1.314 - 0.048 * front_c
        nz = 0.012 + math.cos(ang) * 0.072
        neck_border_pts.append(np.array([nx, ny, nz]))
    zari.add(*_loft_chain(neck_border_pts, [0.006] * 25, [0.004] * 25, [[("chest", 0.92), ("neck", 0.08)] for _ in range(25)], nu=10, cap_start=True, cap_end=True))

    # D. Arms, Rounded Deltoid Sleeves with Gold Zari Cuffs, & Sculpted 5-Fingered Hands
    for side in ("L", "R"):
        sx = 1.0 if side == "L" else -1.0
        sh_p = np.array([sx * 0.158, 1.300, 0.000])
        el_p = np.array([sx * 0.348, 1.135, 0.005])
        wr_p = np.array([sx * 0.518, 0.988, 0.010])
        fwd_arm = (wr_p - sh_p)
        fwd_arm /= np.linalg.norm(fwd_arm)

        # Spherical crimson deltoid cap centered on sh_p + short sleeve weighted 100% upperArm (zero tear at any angle!)
        silk.add(*_uv_sphere(sh_p.tolist(), 0.055, 0.053, 0.051, f"upperArm_{side}", nu=18, nv=14))
        sl_pts = [sh_p + (el_p - sh_p) * f for f in (0.04, 0.14, 0.25, 0.35)]
        sl_bw = [[(f"upperArm_{side}", 1.0)] for _ in range(4)]
        silk.add(*_loft_chain(sl_pts, [0.052, 0.050, 0.047, 0.045], [0.050, 0.048, 0.045, 0.043], sl_bw, nu=22, cap_start=False))
        zari_sl_pts = [sh_p + (el_p - sh_p) * f for f in (0.33, 0.44)]
        zari.add(*_loft_chain(zari_sl_pts, [0.046, 0.044], [0.044, 0.042], [[(f"upperArm_{side}", 1.0)], [(f"upperArm_{side}", 1.0)]], nu=22))

        # Continuous bare arm skin (bicep -> elbow -> forearm -> wrist)
        arm_fracs = [0.22, 0.44, 0.68, 0.90, 1.0, 1.12, 1.35, 1.62, 1.88, 2.00]
        arm_pts = []
        arm_rx = [0.040, 0.039, 0.038, 0.034, 0.032, 0.033, 0.032, 0.028, 0.024, 0.022]
        arm_rz = [0.039, 0.038, 0.037, 0.033, 0.031, 0.032, 0.031, 0.026, 0.021, 0.017]
        arm_bw = []
        for f in arm_fracs:
            if f <= 1.0:
                p = sh_p + (el_p - sh_p) * f
                if f > 0.85:
                    t = (f - 0.85) / 0.30
                    bw = [(f"upperArm_{side}", 1.0 - t), (f"forearm_{side}", t)]
                else:
                    bw = [(f"upperArm_{side}", 1.0)]
            else:
                lf = f - 1.0
                p = el_p + (wr_p - el_p) * lf
                if lf < 0.15:
                    t = (lf + 0.15) / 0.30
                    bw = [(f"upperArm_{side}", 1.0 - t), (f"forearm_{side}", t)]
                elif lf > 0.88:
                    t = (lf - 0.88) / 0.22
                    bw = [(f"forearm_{side}", 1.0 - t * 0.7), (f"hand_{side}", t * 0.7)]
                else:
                    bw = [(f"forearm_{side}", 1.0)]
            arm_pts.append(p)
            arm_bw.append(bw)
        skin_body.add(*_loft_chain(arm_pts, arm_rx, arm_rz, arm_bw, v_range=(0.05, 0.65), nu=20, cap_start=True, cap_end=True))

        # Stacked gold wrist bangles
        for off in (-0.014, -0.024):
            bp = wr_p + fwd_arm * off
            gold.add(*_loft_chain(
                [bp - fwd_arm * 0.004, bp + fwd_arm * 0.004],
                [0.027, 0.027], [0.022, 0.022],
                [[(f"forearm_{side}", 1.0)], [(f"forearm_{side}", 1.0)]],
                nu=18,
            ))

        # Sculpted 5-fingered human hand (palm + 5 tapered rigged fingers with alta-red tips!)
        palm_norm = np.array([0.0, 0.0, 1.0])
        lat = np.cross(palm_norm, fwd_arm)
        lat /= np.linalg.norm(lat)
        if sx < 0:
            lat = -lat
        palm_pts = [
            wr_p - fwd_arm * 0.004,
            wr_p + fwd_arm * 0.022,
            wr_p + fwd_arm * 0.048,
            wr_p + fwd_arm * 0.070,
        ]
        palm_bw = [[(f"hand_{side}", 0.7), (f"forearm_{side}", 0.3)]] + [[(f"hand_{side}", 1.0)] for _ in range(3)]
        skin_body.add(*_loft_chain(
            palm_pts,
            [0.022, 0.030, 0.033, 0.028],
            [0.015, 0.014, 0.012, 0.010],
            palm_bw,
            v_range=(0.30, 0.88),
            nu=16,
            cap_start=True,
            cap_end=True,
        ))

        finger_specs = [
            ("thumb", 0.026, 0.020, [0.024, 0.022, 0.018], 0.42, 0.0090),
            ("index", 0.068, 0.016, [0.026, 0.019, 0.015], 0.06, 0.0076),
            ("middle", 0.072, 0.005, [0.029, 0.021, 0.016], 0.00, 0.0080),
            ("ring", 0.069, -0.007, [0.026, 0.019, 0.015], -0.05, 0.0074),
            ("pinky", 0.064, -0.019, [0.021, 0.016, 0.013], -0.12, 0.0064),
        ]
        for fname, base_f, base_l, seg_lens, splay, r_base in finger_specs:
            fdir = fwd_arm * math.cos(splay) + lat * math.sin(splay)
            fdir /= np.linalg.norm(fdir)
            cur = wr_p + fwd_arm * base_f + lat * base_l + palm_norm * (0.004 if fname == "thumb" else 0.0)
            f_pts = [cur - fdir * 0.006]
            f_rx = [r_base]
            f_rz = [r_base * 0.85]
            f_bw = [[(f"hand_{side}", 0.5), (f"{fname}1_{side}", 0.5)]]
            for j, slen in enumerate(seg_lens, start=1):
                cur = cur + fdir * slen
                f_pts.append(cur)
                taper = 1.0 - 0.14 * j
                f_rx.append(r_base * taper)
                f_rz.append(r_base * 0.82 * taper)
                b_cur = f"{fname}{j}_{side}"
                b_prev = f"{fname}{j-1}_{side}" if j > 1 else f"hand_{side}"
                f_bw.append([(b_cur, 0.75), (b_prev, 0.25)])
            skin_body.add(*_loft_chain(
                f_pts, f_rx, f_rz, f_bw,
                v_range=(0.55, 0.96), nu=12, cap_start=True, cap_end=True,
            ))

    # E. Full-Length Pleated Crimson Silk Dhoti Sari Pants + Wide Gold Zari Ankle Cuffs + Feet
    # Seamless fitted waist/hip drape wrapping cleanly over upper thigh sockets (zero horizontal corner shelf)
    pelvis_pts = [np.array([0.0, y, 0.002]) for y in np.linspace(0.71, 0.89, 6)]
    pelvis_bw = [[("hips", 1.0)] for _ in range(6)]
    silk.add(*_loft_chain(
        pelvis_pts,
        [0.192, 0.184, 0.172, 0.158, 0.144, 0.133],
        [0.132, 0.128, 0.120, 0.112, 0.102, 0.095],
        pelvis_bw, nu=36, pleat_amp=0.025, pleat_freq=10,
    ))

    for side in ("L", "R"):
        sx = 1.0 if side == "L" else -1.0
        hp = np.array([sx * 0.095, 0.840, 0.000])
        kn = np.array([sx * 0.095, 0.455, 0.005])
        an = np.array([sx * 0.095, 0.075, -0.010])

        # Draped billowing pleated dhoti pant tucked cleanly inside pelvis wrap (zero hip corner)
        leg_fracs = [0.02, 0.18, 0.38, 0.62, 0.86, 1.0, 1.15, 1.38, 1.62, 1.78]
        leg_pts = []
        leg_rx = [0.068, 0.094, 0.104, 0.094, 0.078, 0.068, 0.066, 0.060, 0.048, 0.042]
        leg_rz = [0.066, 0.090, 0.098, 0.088, 0.074, 0.066, 0.064, 0.058, 0.046, 0.040]
        leg_bw = []
        for f in leg_fracs:
            if f <= 1.0:
                p = hp + (kn - hp) * f
                if f < 0.08:
                    bw = [("hips", 1.0)]
                elif f < 0.26:
                    t = (f - 0.08) / 0.18
                    bw = [("hips", 1.0 - t), (f"thigh_{side}", t)]
                elif f > 0.85:
                    t = (f - 0.85) / 0.30
                    bw = [(f"thigh_{side}", 1.0 - t), (f"shin_{side}", t)]
                else:
                    bw = [(f"thigh_{side}", 1.0)]
            else:
                lf = f - 1.0
                p = kn + (an - kn) * lf
                if lf < 0.15:
                    t = (lf + 0.15) / 0.30
                    bw = [(f"thigh_{side}", 1.0 - t), (f"shin_{side}", t)]
                else:
                    bw = [(f"shin_{side}", 1.0)]
            leg_pts.append(p)
            leg_bw.append(bw)
        silk.add(*_loft_chain(leg_pts, leg_rx, leg_rz, leg_bw, nu=24, pleat_amp=0.055, pleat_freq=8, cap_start=False))

        # Wide Gold Zari ankle cuff (matching reference video!)
        cuff_pts = [kn + (an - kn) * f for f in (0.77, 0.83, 0.88)]
        zari.add(*_loft_chain(cuff_pts, [0.044, 0.042, 0.040], [0.042, 0.040, 0.038], [[(f"shin_{side}", 1.0)] for _ in range(3)], nu=20))

        # Thick multi-row Brass/Gold Ghungroo anklets above ankle
        for row_f, bell_r in ((0.895, 0.0082), (0.922, 0.0085), (0.948, 0.0080)):
            gp = kn + (an - kn) * row_f
            n_bells = 14
            for bi in range(n_bells):
                ang = (bi / n_bells) * 2.0 * math.pi + (0.2 if row_f > 0.91 else 0.0)
                bx = gp[0] + math.cos(ang) * 0.041
                bz = gp[2] + math.sin(ang) * 0.041
                gold.add(*_uv_sphere([float(bx), float(gp[1]), float(bz)], bell_r, bell_r, bell_r, f"shin_{side}", nu=10, nv=8))

        # Bare ankle & sculpted foot with red alta rim
        ankle_skin_pts = [kn + (an - kn) * f for f in (0.94, 1.00)]
        skin_body.add(*_loft_chain(ankle_skin_pts, [0.032, 0.030], [0.032, 0.032], [[(f"shin_{side}", 0.5), (f"foot_{side}", 0.5)], [(f"foot_{side}", 1.0)]], v_range=(0.2, 0.6), nu=16))

        foot_pts = [
            np.array([sx * 0.095, 0.036, -0.032]),  # heel
            np.array([sx * 0.095, 0.034, 0.015]),   # midfoot arch
            np.array([sx * 0.095, 0.026, 0.075]),   # ball
            np.array([sx * 0.095, 0.017, 0.128]),   # toes
        ]
        skin_body.add(*_loft_chain(
            foot_pts,
            [0.030, 0.033, 0.037, 0.029],
            [0.025, 0.026, 0.019, 0.012],
            [[(f"foot_{side}", 1.0)] for _ in range(4)],
            v_range=(0.55, 0.98),
            nu=16,
            cap_start=True,
            cap_end=True,
        ))

    # F. Wide Central Pleated Visiri Fan with Broad Gold Zari Lower Panel (matching reference!)
    fan_cols = 37
    fan_rows = 18
    f_verts = np.zeros((fan_rows * fan_cols, 3), dtype=np.float32)
    f_uvs = np.zeros((fan_rows * fan_cols, 2), dtype=np.float32)
    f_jnts = np.zeros((fan_rows * fan_cols, 4), dtype=np.uint16)
    f_wgts = np.zeros((fan_rows * fan_cols, 4), dtype=np.float32)
    f_tris_crimson = []
    f_tris_zari = []

    b_hips = BONE_INDEX["hips"]
    b_thL = BONE_INDEX["thigh_L"]
    b_thR = BONE_INDEX["thigh_R"]
    b_shL = BONE_INDEX["shin_L"]
    b_shR = BONE_INDEX["shin_R"]

    for ir in range(fan_rows):
        vt = ir / (fan_rows - 1)  # 0 (waist y=0.87) -> 1 (hem y=0.22)
        y = 0.870 - vt * 0.650
        half_w = 0.075 + vt * 0.165  # flares gently from 15cm at waist to 48cm at shin
        pleat_depth = 0.004 + vt * 0.018
        for ic in range(fan_cols):
            ut = ic / (fan_cols - 1)  # 0 (right -X) -> 1 (left +X)
            s_u = ut * 2.0 - 1.0  # -1..+1
            x = s_u * half_w
            pleat_wave = math.sin(s_u * math.pi * 11.0)
            arc_z = 0.112 + 0.028 * (1.0 - s_u * s_u) + vt * 0.018 + pleat_depth * pleat_wave
            idx = ir * fan_cols + ic
            f_verts[idx] = [x, y, arc_z]
            f_uvs[idx] = [ut, vt]

            # Smooth weights across hips, thigh.L/R, shin.L/R so Visiri stretches open cleanly with aramandi!
            w_hips = max(0.0, 1.0 - vt * 1.45)
            w_legs = 1.0 - w_hips
            side_L = 0.5 + 0.5 * s_u  # 0 at -X (right leg), 1 at +X (left leg)
            side_R = 1.0 - side_L
            shin_frac = np.clip((vt - 0.55) / 0.45, 0.0, 1.0)
            thigh_frac = 1.0 - shin_frac
            j_row = [b_hips, b_thL, b_thR, b_shL if side_L >= side_R else b_shR]
            w_row = [
                w_hips,
                w_legs * side_L * thigh_frac,
                w_legs * side_R * thigh_frac,
                w_legs * (side_L if side_L >= side_R else side_R) * shin_frac,
            ]
            f_jnts[idx] = j_row
            f_wgts[idx] = w_row

    for ir in range(fan_rows - 1):
        vt_mid = (ir + 0.5) / (fan_rows - 1)
        for ic in range(fan_cols - 1):
            ut_mid = (ic + 0.5) / (fan_cols - 1)
            a = ir * fan_cols + ic
            b = ir * fan_cols + (ic + 1)
            c = (ir + 1) * fan_cols + ic
            d = (ir + 1) * fan_cols + (ic + 1)
            # Broad gold zari lower panel + center gold zari border strip (matching reference video!)
            is_zari = (vt_mid > 0.56) or (abs(ut_mid - 0.5) < 0.11)
            target = f_tris_zari if is_zari else f_tris_crimson
            target.extend([a, c, b, b, c, d])

    silk.add(f_verts, f_uvs, f_jnts, f_wgts, np.array(f_tris_crimson, dtype=np.uint32))
    zari.add(f_verts.copy(), f_uvs.copy(), f_jnts.copy(), f_wgts.copy(), np.array(f_tris_zari, dtype=np.uint32))

    # G. Ornate Oddiyanam Waistband & Medallions + Chest Jewelry (Kasu Mala & Haram)
    belt_pts = [np.array([0.0, 0.870, 0.002]), np.array([0.0, 0.895, 0.003])]
    gold.add(*_loft_chain(belt_pts, [0.138, 0.136], [0.100, 0.098], [[("hips", 1.0)], [("hips", 1.0)]], nu=32))
    for i in range(-4, 5):
        ang = i * 0.34
        mx = math.sin(ang) * 0.140
        mz = math.cos(ang) * 0.104 + 0.002
        gold.add(*_uv_sphere([mx, 0.876, mz], 0.017, 0.020, 0.007, "hips", nu=14, nv=10))
        if i % 2 == 0:
            ruby.add(*_uv_sphere([mx, 0.876, mz + 0.006], 0.0055, 0.0055, 0.003, "hips", nu=8, nv=8))

    # Choker (Kasu Mala) resting naturally at neck base (y=1.345) & U-shaped Long Haram Necklace on chest
    for bi in range(15):
        ang = ((bi / 14.0) - 0.5) * math.pi * 1.1
        cx = math.sin(ang) * 0.058
        cz = math.cos(ang) * 0.056 + 0.004
        gold.add(*_uv_sphere([cx, 1.345, cz], 0.0085, 0.010, 0.006, "neck", nu=10, nv=8))
    haram_pts = []
    for k in range(15):
        t = (k / 14.0) * 2.0 - 1.0
        hx = t * 0.072
        hy = 1.155 + 0.165 * (t * t)
        hz = 0.118 * math.cos(t * 0.55) + 0.012 * (1.0 - t * t)
        haram_pts.append(np.array([hx, hy, hz]))
    gold.add(*_loft_chain(haram_pts, [0.0085] * 15, [0.007] * 15, [[("chest", 1.0)] for _ in range(15)], nu=10, cap_start=True, cap_end=True))
    gold.add(*_uv_sphere([0.0, 1.148, 0.130], 0.014, 0.018, 0.007, "chest", nu=12, nv=10))
    ruby.add(*_uv_sphere([0.0, 1.148, 0.136], 0.007, 0.007, 0.004, "chest", nu=10, nv=8))

    # H. Hair, Kondai Crown Bun, Full Jasmine Gajra, Side Crimson Flowers, Back Jadai Braid & Head Jewelry
    # Sleek hair cap covering top & back of cranium (leaves face clear!)
    hair_nu, hair_nv = 44, 24
    h_verts = []
    h_uvs = []
    for iv in range(hair_nv):
        phi = (iv / (hair_nv - 1)) * (math.pi * 0.66)
        sp, cp = math.sin(phi), math.cos(phi)
        for iu in range(hair_nu):
            theta = ((iu / hair_nu) - 0.5) * 2.0 * math.pi
            st, ct = math.sin(theta), math.cos(theta)
            # Soft center-parted temple curve lifting cleanly above brows & bindi (no flat fringe)
            front_lift = 0.056 * max(0.0, ct) ** 1.15 + 0.012 * math.exp(-((theta / 0.22) ** 2))
            y = 1.514 + 0.114 * cp + front_lift * (phi / (math.pi * 0.66))
            rx = 0.0755 * sp
            rz = 0.0915 * sp
            h_verts.append([rx * st, y, 0.002 + rz * ct])
            h_uvs.append([iu / hair_nu, iv / (hair_nv - 1)])
    h_verts_arr = np.array(h_verts, dtype=np.float32)
    h_j, h_w = _rigid_weights(len(h_verts_arr), "head")
    hair.add(h_verts_arr, np.array(h_uvs, dtype=np.float32), h_j, h_w, _grid_triangles(hair_nu, hair_nv, wrap_u=True))

    # Top Kondai bun & Lush Overlapping Mallipoo (Jasmine) Horseshoe Wreath behind sleek center-parted hairline
    hair.add(*_uv_sphere([0.0, 1.608, -0.024], 0.056, 0.048, 0.056, "head", nu=20, nv=14))
    rng_g = np.random.default_rng(7)
    for row_i, (ry, rrad, cz, n_buds) in enumerate((
        (1.564, 0.080, -0.014, 34),
        (1.579, 0.077, -0.017, 32),
        (1.594, 0.072, -0.020, 30),
        (1.610, 0.063, -0.023, 26),
        (1.624, 0.050, -0.026, 20),
    )):
        phase = 0.5 / n_buds if (row_i % 2) else 0.0
        for bi in range(n_buds):
            ang = ((bi / n_buds) + phase) * 2.0 * math.pi + float(rng_g.uniform(-0.05, 0.05))
            bx = math.sin(ang) * rrad
            bz = cz + math.cos(ang) * rrad
            if bz > 0.036 and ry < 1.612:
                continue
            r_bud = float(rng_g.uniform(0.013, 0.016))
            jasmine.add(*_uv_sphere([bx, ry + float(rng_g.uniform(-0.0025, 0.0025)), bz], r_bud, r_bud * 0.90, r_bud, "head", nu=8, nv=6))
    for sx in (-1.0, 1.0):
        for k in range(6):
            t = k / 5.0
            bx = sx * (0.072 + 0.011 * math.sin(t * math.pi))
            by = 1.562 - t * 0.058
            bz = 0.008 - t * 0.036
            jasmine.add(*_uv_sphere([bx, by, bz], 0.013, 0.012, 0.012, "head", nu=9, nv=7))
        ruby.add(*_uv_sphere([sx * 0.075, 1.530, -0.018], 0.016, 0.024, 0.015, "head", nu=10, nv=8))

    # Nethi Chutti (Maang Tikka), Surya & Chandra, Gold Jhumka earrings
    gold.add(*_uv_sphere([0.0, 1.552, 0.074], 0.008, 0.011, 0.005, "head", nu=12, nv=10))
    ruby.add(*_uv_sphere([0.0, 1.551, 0.079], 0.004, 0.004, 0.003, "head", nu=8, nv=8))
    gold.add(*_loft_chain(
        [np.array([0.0, 1.558, 0.072]), np.array([0.0, 1.595, 0.048]), np.array([0.0, 1.618, 0.010])],
        [0.0035, 0.0035, 0.0035], [0.003, 0.003, 0.003],
        [[("head", 1.0)] for _ in range(3)], nu=8,
    ))
    gold.add(*_uv_sphere([-0.036, 1.568, 0.056], 0.011, 0.011, 0.004, "head", nu=12, nv=10))  # Surya
    gold.add(*_uv_sphere([0.036, 1.568, 0.056], 0.011, 0.008, 0.004, "head", nu=12, nv=10))   # Chandra
    for sx in (-1.0, 1.0):
        gold.add(*_uv_sphere([sx * 0.076, 1.488, 0.002], 0.008, 0.008, 0.006, "head", nu=10, nv=8))
        gold.add(*_loft_chain(
            [np.array([sx * 0.080, 1.480, 0.002]), np.array([sx * 0.081, 1.462, 0.002])],
            [0.005, 0.013], [0.005, 0.013], [[("head", 1.0)], [("head", 1.0)]], nu=12, cap_end=True,
        ))
        jasmine.add(*_uv_sphere([sx * 0.081, 1.456, 0.002], 0.0045, 0.0045, 0.0045, "head", nu=8, nv=8))

    # Articulated Back Jadai Braid + Billai medallions + Kunjalam tassels
    braid_pts = [np.array([0.0, 1.420 - i * 0.078, -0.072 - i * 0.004]) for i in range(6)]
    braid_rx = [0.024, 0.021, 0.018, 0.015, 0.012, 0.009]
    braid_bw = [[("braid", min(1.0, 0.35 + i * 0.16)), ("head", max(0.0, 0.65 - i * 0.16))] for i in range(6)]
    hair.add(*_loft_chain(braid_pts, braid_rx, braid_rx, braid_bw, nu=14, cap_end=True))
    for i in range(1, 5):
        bp = braid_pts[i]
        jasmine.add(*_uv_sphere([float(bp[0]), float(bp[1]), float(bp[2] - braid_rx[i] - 0.003)], 0.013, 0.010, 0.006, "braid", nu=10, nv=8))
    for sx in (-1.0, 1.0):
        tp = braid_pts[-1]
        hair.add(*_uv_sphere([sx * 0.011, float(tp[1] - 0.025), float(tp[2])], 0.011, 0.014, 0.011, "braid", nu=10, nv=8))
        gold.add(*_uv_sphere([sx * 0.011, float(tp[1] - 0.012), float(tp[2])], 0.007, 0.006, 0.007, "braid", nu=8, nv=8))

    return [p.finalize() for p in (skin_face, skin_body, eyeballs, silk, zari, gold, hair, jasmine, ruby)]


# ---------------------------------------------------------------------------
# 6. Binary GLB 2.0 Serializer
# ---------------------------------------------------------------------------
def build_glb(out_path: Path) -> None:
    parts = build_all_parts()

    textures_png = [
        ("skin_face", make_skin_face_texture()),
        ("skin_body", make_skin_body_texture()),
        ("eye", make_eye_texture()),
        ("silk", make_silk_texture()),
        ("zari", make_zari_texture()),
        ("jewelry", make_jewelry_texture()),
        ("skin_face_nrm", make_skin_face_normal_map()),
        ("silk_nrm", make_silk_normal_map()),
    ]

    bin_chunks: list[bytes] = []
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []

    byte_offset = 0

    def append_bytes(data: bytes, target: int | None = None) -> int:
        nonlocal byte_offset
        pad = (-len(data)) % 4
        padded = data + b"\x00" * pad
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": byte_offset, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        bin_chunks.append(padded)
        byte_offset += len(padded)
        return bv_idx

    def add_accessor(
        arr: np.ndarray,
        comp_type: int,
        acc_type: str,
        target: int | None = None,
        with_minmax: bool = False,
    ) -> int:
        bv_idx = append_bytes(arr.tobytes(), target=target)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if with_minmax:
            acc["min"] = [float(x) for x in np.min(arr, axis=0)]
            acc["max"] = [float(x) for x in np.max(arr, axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    # Images & Textures
    for idx, (tname, png_data) in enumerate(textures_png):
        bv_idx = append_bytes(png_data, target=None)
        images.append({"bufferView": bv_idx, "mimeType": "image/png", "name": tname})
        textures.append({"sampler": 0, "source": idx})

    materials = [
        {"name": "SkinFace", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.01, "roughnessFactor": 0.45}, "emissiveFactor": [0.105, 0.084, 0.066]},
        {"name": "SkinBody", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}, "metallicFactor": 0.01, "roughnessFactor": 0.45}, "emissiveFactor": [0.065, 0.050, 0.038]},
        {"name": "Eye", "pbrMetallicRoughness": {"baseColorTexture": {"index": 2}, "metallicFactor": 0.04, "roughnessFactor": 0.08}, "emissiveFactor": [0.22, 0.21, 0.20]},
        {"name": "CrimsonSilk", "doubleSided": True, "pbrMetallicRoughness": {"baseColorTexture": {"index": 3}, "metallicFactor": 0.08, "roughnessFactor": 0.42}, "normalTexture": {"index": 7, "scale": 0.65}},
        {"name": "GoldZari", "doubleSided": True, "pbrMetallicRoughness": {"baseColorTexture": {"index": 4}, "metallicFactor": 0.78, "roughnessFactor": 0.26}, "normalTexture": {"index": 7, "scale": 0.45}},
        {"name": "TempleGold", "pbrMetallicRoughness": {"baseColorTexture": {"index": 5}, "metallicFactor": 0.86, "roughnessFactor": 0.22}},
        {"name": "Hair", "doubleSided": True, "pbrMetallicRoughness": {"baseColorFactor": [0.04, 0.03, 0.045, 1.0], "metallicFactor": 0.04, "roughnessFactor": 0.50}},
        {"name": "Jasmine", "pbrMetallicRoughness": {"baseColorFactor": [0.98, 0.96, 0.90, 1.0], "metallicFactor": 0.01, "roughnessFactor": 0.54}},
        {"name": "RubyAccent", "pbrMetallicRoughness": {"baseColorFactor": [0.64, 0.06, 0.13, 1.0], "metallicFactor": 0.22, "roughnessFactor": 0.24}},
    ]

    # Inverse bind matrices (identity rotation, pure -bone_world_pos translation)
    inv_bind_mats = np.zeros((len(BONE_DEFS), 4, 4), dtype=np.float32)
    for i, (_, _, wpos) in enumerate(BONE_DEFS):
        m = np.eye(4, dtype=np.float32)
        m[0, 3] = -wpos[0]
        m[1, 3] = -wpos[1]
        m[2, 3] = -wpos[2]
        # glTF uses column-major MAT4
        inv_bind_mats[i] = m.T
    ibm_acc = add_accessor(inv_bind_mats.reshape(len(BONE_DEFS), 16), 5126, "MAT4")

    # Nodes: 0 = DancerRoot, 1 = DancerMesh, 2..(2+N_BONES-1) = Bones
    bone_node_start = 2
    nodes: list[dict[str, Any]] = [
        {"name": "DancerRoot", "children": [1, bone_node_start]},
        {"name": "DancerMesh", "mesh": 0, "skin": 0},
    ]
    children_map: dict[int, list[int]] = {i: [] for i in range(len(BONE_DEFS))}
    for i, (bname, pname, wpos) in enumerate(BONE_DEFS):
        if pname is not None:
            children_map[BONE_INDEX[pname]].append(bone_node_start + i)
    for i, (bname, pname, wpos) in enumerate(BONE_DEFS):
        if pname is None:
            rel = wpos
        else:
            ppos = BONE_DEFS[BONE_INDEX[pname]][2]
            rel = [wpos[0] - ppos[0], wpos[1] - ppos[1], wpos[2] - ppos[2]]
        node: dict[str, Any] = {
            "name": bname,
            "translation": [round(float(x), 5) for x in rel],
        }
        if children_map[i]:
            node["children"] = children_map[i]
        nodes.append(node)

    # Mesh primitives (all share skin 0; primitive 0 also carries the 5 facial morph targets)
    primitives: list[dict[str, Any]] = []
    for p_idx, part in enumerate(parts):
        pos_acc = add_accessor(part["positions"], 5126, "VEC3", target=34962, with_minmax=True)
        norm_acc = add_accessor(part["normals"], 5126, "VEC3", target=34962)
        uv_acc = add_accessor(part["uvs"], 5126, "VEC2", target=34962)
        jnt_acc = add_accessor(part["joints"], 5123, "VEC4", target=34962)
        wgt_acc = add_accessor(part["weights"], 5126, "VEC4", target=34962)
        idx_acc = add_accessor(part["indices"], 5125, "SCALAR", target=34963)
        prim: dict[str, Any] = {
            "attributes": {
                "POSITION": pos_acc,
                "NORMAL": norm_acc,
                "TEXCOORD_0": uv_acc,
                "JOINTS_0": jnt_acc,
                "WEIGHTS_0": wgt_acc,
            },
            "indices": idx_acc,
            "material": part["material"],
        }
        if part["morphs"]:
            prim["targets"] = [
                {"POSITION": add_accessor(delta, 5126, "VEC3", target=34962, with_minmax=True)}
                for delta in part["morphs"]
            ]
        primitives.append(prim)

    mesh_obj = {
        "name": "BharatanatyamHumanDancer",
        "primitives": primitives,
        "extras": {"targetNames": ["smile", "browRaise", "browFocus", "blink", "mouthOpen"]},
    }

    gltf = {
        "asset": {"version": "2.0", "generator": "nritya-human-dancer-builder"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "meshes": [mesh_obj],
        "skins": [
            {
                "name": "DancerSkeleton",
                "inverseBindMatrices": ibm_acc,
                "skeleton": bone_node_start,
                "joints": [bone_node_start + i for i in range(len(BONE_DEFS))],
            }
        ],
        "materials": materials,
        "textures": textures,
        "images": images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 33071}],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "buffers": [{"byteLength": byte_offset}],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_chunk = json_bytes + b" " * json_pad
    bin_data = b"".join(bin_chunks)
    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_data)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total_len))
        fh.write(struct.pack("<II", len(json_chunk), 0x4E4F534A))
        fh.write(json_chunk)
        fh.write(struct.pack("<II", len(bin_data), 0x004E4942))
        fh.write(bin_data)

    total_tris = sum(len(p["indices"]) // 3 for p in parts)
    total_verts = sum(len(p["positions"]) for p in parts)
    print(f"Wrote {out_path} ({total_len / 1024:.1f} KB, {total_verts} verts, {total_tris} tris, {len(BONE_DEFS)} bones)")


if __name__ == "__main__":
    build_glb(OUT_GLB)
