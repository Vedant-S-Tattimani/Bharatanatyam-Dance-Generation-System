"""
Build a high-detail sculpted A-pose human Bharatanatyam dancer GLB
(`frontend/assets/nritya_human_dancer.glb`) with:
  - Continuous C1-smooth human anatomy + front-dense craniofacial sculpt
    with sculpted eyelid folds, tear ducts, oral cavity + inner teeth
  - Grafted ZBrush temple jewelry medallions from bharatanatyam_dancer.glb
    when available (clean procedural fallback otherwise)
  - Full 52 Apple ARKit morph targets (extras.targetNames) synchronized on both
    HumanFaceAndNeck skin and 3D EyelashCards (1:1 match to MediaPipe FaceLandmarker)
  - Layered transparent PNG alpha cards for individual hair wisps & 3D eyelashes
  - Articulated Spring Bones (visiri_L/C/R lower silk pleats, jhumka_L/R earrings,
    and multi-segment braid_1/2/3 Jadai whip chain) alongside 52 body+finger bones
  - Full crimson Kanjeevaram silk costume, Visiri fan, Oddiyanam, Kasu Mala,
    Haram, bangles, multi-row Ghungroos, Kondai bun & dense Jasmine Gajra crown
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
IMPORTED_SCULPT_GLB = (
    ROOT / "data" / "imported_models" / "bharathanatyam-dancer" / "derived" / "bharatanatyam_dancer.glb"
)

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
ARKIT_INDEX = {name: i for i, name in enumerate(ARKIT_52_NAMES)}

# ---------------------------------------------------------------------------
# 1. Clean Symmetric A-Pose Skeleton + 8 Spring Physics Child Bones (60 total)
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
    ("toe_L", "foot_L", [0.095, 0.018, 0.068]),
    ("thigh_R", "hips", [-0.095, 0.840, 0.0]),
    ("shin_R", "thigh_R", [-0.095, 0.455, 0.005]),
    ("foot_R", "shin_R", [-0.095, 0.075, -0.010]),
    ("toe_R", "foot_R", [-0.095, 0.018, 0.068]),
]


def _add_finger_and_spring_bones() -> None:
    """Append 15 articulated finger bones per hand plus 8 secondary spring-physics bones."""
    for side_tag, sx in (("L", 1.0), ("R", -1.0)):
        parent_hand = f"hand_{side_tag}"
        wrist = np.array([sx * 0.518, 0.988, 0.010], dtype=float)
        elbow = np.array([sx * 0.348, 1.135, 0.005], dtype=float)
        fwd = wrist - elbow
        fwd /= np.linalg.norm(fwd)
        palm_norm = np.array([0.0, 0.0, 1.0], dtype=float)
        lat = np.cross(palm_norm, fwd)
        lat /= np.linalg.norm(lat)
        if sx < 0:
            lat = -lat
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

    # Secondary Spring-Bone chains for Jhumkas, Jadai braid & Visiri lower silk pleats
    BONE_DEFS.extend([
        ("jhumka_L", "head", [0.078, 1.482, 0.002]),
        ("jhumka_R", "head", [-0.078, 1.482, 0.002]),
        ("braid_1", "braid", [0.0, 1.320, -0.078]),
        ("braid_2", "braid_1", [0.0, 1.180, -0.084]),
        ("braid_3", "braid_2", [0.0, 1.040, -0.090]),
        ("visiri_L", "hips", [0.095, 0.540, 0.132]),
        ("visiri_C", "hips", [0.0, 0.540, 0.144]),
        ("visiri_R", "hips", [-0.095, 0.540, 0.132]),
    ])


_add_finger_and_spring_bones()
BONE_INDEX = {name: i for i, (name, _, _) in enumerate(BONE_DEFS)}


# ---------------------------------------------------------------------------
# 2. High-Resolution Textures & Transparent Alpha Cards
# ---------------------------------------------------------------------------
def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def make_skin_face_texture(w: int = 1024, h: int = 1024) -> bytes:
    """Warm radiant Indian skin + classical kohl makeup in cylindrical face UV space."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array([228.0, 178.0, 142.0], dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = yy / h
    theta = (u - 0.5) * (2.0 * math.pi)
    y = 1.620 - v * 0.375

    # Soft luminance on forehead, nose bridge & cheekbones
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

    # Inner tear-caruncle warmth & subtle philtrum
    for sx in (-1.0, 1.0):
        caruncle = np.exp(-((theta - sx * 0.18) / 0.035) ** 2) * np.exp(-((y - 1.504) / 0.004) ** 2) * 0.35
        arr[:, :, 0] = arr[:, :, 0] * (1 - caruncle) + 210.0 * caruncle
        arr[:, :, 1] = arr[:, :, 1] * (1 - caruncle) + 115.0 * caruncle
        arr[:, :, 2] = arr[:, :, 2] * (1 - caruncle) + 112.0 * caruncle

    # Classic Bharatanatyam arched kohl eyebrows
    for sx in (-1.0, 1.0):
        t_rel = (theta * sx - 0.345) / 0.195
        brow_y = 1.528 + 0.0068 * (1.0 - t_rel ** 2) - 0.0020 * np.maximum(0.0, t_rel)
        brow_mask = np.exp(-((y - brow_y) / 0.0024) ** 2) * np.exp(-np.maximum(0.0, np.abs(t_rel) - 0.88) ** 2 / 0.04)
        brow_mask = np.clip(brow_mask * 0.92, 0.0, 1.0)
        arr = arr * (1.0 - brow_mask[:, :, None]) + np.array([22.0, 15.0, 17.0]) * brow_mask[:, :, None]

    # Delicate kohl eyeliner (Kaajal) & winged outer corners
    for sx in (-1.0, 1.0):
        et = (theta * sx - 0.365) / 0.205
        ey = y - 1.506
        up_curve = 0.0082 * np.sqrt(np.clip(1.0 - et ** 2, 0.0, 1.0)) + 0.0026 * np.maximum(0.0, et - 0.55)
        up_mask = np.exp(-((ey - up_curve) / 0.0020) ** 2) * np.exp(-np.maximum(0.0, np.abs(et) - 1.12) ** 2 / 0.03)
        lo_curve = -0.0062 * np.sqrt(np.clip(1.0 - et ** 2, 0.0, 1.0))
        lo_mask = np.exp(-((ey - lo_curve) / 0.0015) ** 2) * np.exp(-np.maximum(0.0, np.abs(et) - 0.96) ** 2 / 0.03)
        kohl = np.clip(np.maximum(up_mask * 0.95, lo_mask * 0.84), 0.0, 1.0)
        arr = arr * (1.0 - kohl[:, :, None]) + np.array([14.0, 10.0, 14.0]) * kohl[:, :, None]

    # Sculpted rose-crimson lips with Cupid's bow & delicate highlight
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

    # Kumkum Bindi + gold accent + Mukkuthi nose stud
    d_bindi = (theta / 0.056) ** 2 + ((y - 1.535) / 0.0056) ** 2
    b_mask = np.clip(np.exp(-d_bindi ** 2 * 1.8), 0.0, 1.0)
    arr = arr * (1.0 - b_mask[:, :, None]) + np.array([196.0, 16.0, 26.0]) * b_mask[:, :, None]
    d_bdot = (theta / 0.017) ** 2 + ((y - 1.535) / 0.0018) ** 2
    bd_mask = np.clip(np.exp(-d_bdot ** 2 * 2.0), 0.0, 1.0)
    arr = arr * (1.0 - bd_mask[:, :, None]) + np.array([250.0, 218.0, 128.0]) * bd_mask[:, :, None]
    d_nose_stud = ((theta - 0.145) / 0.014) ** 2 + ((y - 1.471) / 0.0018) ** 2
    ns_mask = np.clip(np.exp(-d_nose_stud ** 2 * 2.0), 0.0, 1.0)
    arr = arr * (1.0 - ns_mask[:, :, None]) + np.array([252.0, 228.0, 152.0]) * ns_mask[:, :, None]

    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").filter(ImageFilter.GaussianBlur(radius=0.7))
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
    """Realistic eyeball texture centered at +Z with true spherical iris aspect ratio."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array([232.0, 224.0, 218.0], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    theta_u = (xx / w - 0.5) * (2.0 * math.pi)
    phi_v = (yy / h - 0.5) * math.pi
    ang_r = np.sqrt(theta_u ** 2 + phi_v ** 2)
    iris_r, pupil_r = 0.62, 0.25
    radial_tex = 0.84 + 0.16 * np.sin(np.arctan2(phi_v, theta_u) * 28.0)
    in_iris = ang_r < iris_r
    limbal = np.exp(-((ang_r - iris_r) / 0.042) ** 2)
    arr[in_iris] = np.array([48.0, 26.0, 18.0]) * radial_tex[in_iris, None]
    arr = arr * (1 - limbal[:, :, None] * 0.65) + np.array([18.0, 10.0, 10.0]) * (limbal[:, :, None] * 0.65)
    arr[ang_r < pupil_r] = np.array([10.0, 8.0, 10.0])
    # Soft upper-eyelid ambient shadow over sclera/iris top for expressive depth
    lid_shadow = np.clip((-phi_v - 0.12) / 0.55, 0.0, 0.35)
    arr *= (1.0 - lid_shadow[:, :, None])
    glint = np.exp(-(((theta_u - 0.14) / 0.07) ** 2 + ((phi_v + 0.14) / 0.07) ** 2) * 2.0)
    arr = arr * (1 - glint[:, :, None]) + np.array([255.0, 250.0, 242.0]) * glint[:, :, None]
    return _png_bytes(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB"))


def make_teeth_oral_texture(w: int = 256, h: int = 256) -> bytes:
    """Deep dark shadowed inner oral cavity + muted shaded enamel teeth band."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = yy / h
    u = xx / w
    in_teeth = (v > 0.45) & (v < 0.59)
    arr[:, :] = np.array([24.0, 8.0, 10.0], dtype=np.float32)
    tooth_grooves = 0.88 + 0.12 * np.cos((u - 0.5) * 44.0) ** 2
    arr[in_teeth] = np.array([138.0, 124.0, 112.0]) * tooth_grooves[in_teeth, None]
    return _png_bytes(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB"))


def make_silk_texture(w: int = 512, h: int = 512) -> bytes:
    """Deep Kanjeevaram crimson silk weave with subtle gold zari shimmer."""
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
    """Tangent-space mulberry silk weave & soft drape normal map."""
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
    stripe = (np.abs(v - 0.12) < 0.025) | (np.abs(v - 0.88) < 0.025)
    arr[stripe] = np.array([138.0, 14.0, 24.0], dtype=np.float32)
    return _png_bytes(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB"))


def make_jewelry_texture(w: int = 256, h: int = 256) -> bytes:
    """22K South Indian temple gold Kempu texture."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array([238.0, 188.0, 78.0], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    arr *= (0.88 + 0.12 * np.sin(xx * 0.4) * np.sin(yy * 0.4))[:, :, None]
    return _png_bytes(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB"))


def make_hair_card_texture(w: int = 512, h: int = 512) -> bytes:
    """RGBA PNG hair strand card with feathered wavy individual strands & translucent ends."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(19)
    for _ in range(180):
        x0 = float(rng.uniform(0.08 * w, 0.92 * w))
        sway = float(rng.uniform(-18.0, 18.0))
        v_top = float(rng.uniform(0.02 * h, 0.18 * h))
        v_bot = float(rng.uniform(0.76 * h, 0.98 * h))
        pts = []
        for k in range(8):
            t = k / 7.0
            px = x0 + sway * math.sin(t * math.pi * 1.2)
            py = v_top + t * (v_bot - v_top)
            pts.append((px, py))
        shade = int(rng.integers(14, 34))
        alpha = int(rng.integers(145, 235))
        draw.line(pts, fill=(shade, shade - 4, shade + 2, alpha), width=int(rng.integers(2, 4)))
    # Smooth fade on top & bottom edges via alpha mask
    arr = np.array(img, dtype=np.float32)
    v = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    u = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    fade_v = np.clip(np.sin(v * math.pi), 0.0, 1.0) ** 0.55
    fade_u = np.clip(np.sin(u * math.pi), 0.0, 1.0) ** 0.35
    arr[:, :, 3] *= fade_v * fade_u
    return _png_bytes(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA").filter(ImageFilter.GaussianBlur(radius=0.5)))


def make_eyelash_card_texture(w: int = 512, h: int = 256) -> bytes:
    """RGBA PNG curved fanned eyelash strand card (root at v=0.95 -> wispy tips at v=0.05)."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(31)
    # Subtle kohl root band
    draw.rectangle([int(0.06 * w), int(0.84 * h), int(0.94 * w), int(0.96 * h)], fill=(12, 8, 12, 230))
    for i in range(62):
        u = 0.08 + 0.84 * (i / 61.0)
        x0 = u * w
        # Outer lashes flare longer & outward
        len_frac = 0.55 + 0.36 * math.sin(u * math.pi * 0.85 + 0.2) + float(rng.uniform(-0.08, 0.08))
        x_tip = x0 + (u - 0.5) * 44.0 + float(rng.uniform(-5.0, 5.0))
        y_root = 0.90 * h
        y_tip = (0.90 - len_frac * 0.82) * h
        pts = [
            (x0, y_root),
            ((x0 + x_tip) * 0.5, (y_root + y_tip) * 0.52),
            (x_tip, y_tip),
        ]
        draw.line(pts, fill=(10, 7, 10, int(rng.integers(190, 250))), width=int(rng.integers(2, 4)))
    return _png_bytes(img.filter(ImageFilter.GaussianBlur(radius=0.4)))


# ---------------------------------------------------------------------------
# 3. Mesh Primitives, ZBrush Jewelry Graft & Skinning Helpers
# ---------------------------------------------------------------------------
class MeshPart:
    def __init__(self, name: str, material_idx: int, n_morphs: int = 0):
        self.name = name
        self.material_idx = material_idx
        self.n_morphs = n_morphs
        self.positions: list[np.ndarray] = []
        self.uvs: list[np.ndarray] = []
        self.joints: list[np.ndarray] = []
        self.weights: list[np.ndarray] = []
        self.indices: list[np.ndarray] = []
        self.morphs: list[list[np.ndarray]] = [[] for _ in range(n_morphs)]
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
        self.positions.append(pos.astype(np.float32))
        self.uvs.append(uv.astype(np.float32))
        self.joints.append(jnt.astype(np.uint16))
        self.weights.append(wgt.astype(np.float32))
        self.indices.append((tri + self.v_offset).astype(np.uint32))
        if self.n_morphs > 0:
            if morphs is not None and len(morphs) == self.n_morphs:
                for m_idx, delta in enumerate(morphs):
                    self.morphs[m_idx].append(delta.astype(np.float32))
            else:
                zero = np.zeros((n, 3), dtype=np.float32)
                for m_idx in range(self.n_morphs):
                    self.morphs[m_idx].append(zero)
        self.v_offset += n

    def finalize(self) -> dict[str, Any]:
        pos = np.concatenate(self.positions, axis=0)
        uv = np.concatenate(self.uvs, axis=0)
        jnt = np.concatenate(self.joints, axis=0)
        wgt = np.concatenate(self.weights, axis=0)
        tri = np.concatenate(self.indices, axis=0)
        norms = compute_vertex_normals(pos, tri)
        morphs = [np.concatenate(m, axis=0) for m in self.morphs] if self.n_morphs > 0 else []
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
    v0, v1, v2 = pos[t[:, 0]], pos[t[:, 1]], pos[t[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(norms, t[:, 0], fn)
    np.add.at(norms, t[:, 1], fn)
    np.add.at(norms, t[:, 2], fn)
    lens = np.linalg.norm(norms, axis=1, keepdims=True)
    return np.where(lens > 1e-8, norms / np.maximum(lens, 1e-8), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))


def _rigid_weights(n: int, bone_name: str) -> tuple[np.ndarray, np.ndarray]:
    j = np.zeros((n, 4), dtype=np.uint16)
    j[:, 0] = BONE_INDEX[bone_name]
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


def _uv_sphere(
    center: list[float],
    rx: float,
    ry: float,
    rz: float,
    bone_name: str,
    nu: int = 20,
    nv: int = 14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cx, cy, cz = center
    verts, uvs = [], []
    for iv in range(nv):
        phi = (iv / (nv - 1)) * math.pi
        sp, cp = math.sin(phi), math.cos(phi)
        for iu in range(nu):
            theta = ((iu / nu) - 0.5) * 2.0 * math.pi
            st, ct = math.sin(theta), math.cos(theta)
            verts.append([cx + rx * sp * st, cy + ry * cp, cz + rz * sp * ct])
            uvs.append([iu / nu, iv / (nv - 1)])
    pos = np.array(verts, dtype=np.float32)
    uv = np.array(uvs, dtype=np.float32)
    j, w = _rigid_weights(len(pos), bone_name)
    return pos, uv, j, w, _grid_triangles(nu, nv, wrap_u=True)


def _loft_chain(
    points: list[np.ndarray],
    rx_list: list[float],
    rz_list: list[float],
    bone_weights_per_ring: list[list[tuple[str, float]]],
    v_range: tuple[float, float] = (0.0, 1.0),
    nu: int = 24,
    cap_start: bool = False,
    cap_end: bool = False,
    pleat_amp: float = 0.0,
    pleat_freq: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loft a smooth closed tubular mesh along 3D spine points with exact analytical skinning."""
    n_rings = len(points)
    verts, uvs, jnts, wgts = [], [], [], []

    for ri in range(n_rings):
        p = points[ri]
        if ri == 0:
            tan = points[1] - points[0]
        elif ri == n_rings - 1:
            tan = points[-1] - points[-2]
        else:
            tan = points[ri + 1] - points[ri - 1]
        t_len = float(np.linalg.norm(tan))
        tan = tan / t_len if t_len > 1e-6 else np.array([0.0, 1.0, 0.0])

        ref = np.array([0.0, 0.0, 1.0]) if abs(tan[2]) < 0.90 else np.array([0.0, 1.0, 0.0])
        right = np.cross(tan, ref)
        r_len = float(np.linalg.norm(right))
        right = right / r_len if r_len > 1e-6 else np.array([1.0, 0.0, 0.0])
        fwd = np.cross(right, tan)
        fwd /= np.linalg.norm(fwd)

        v_val = v_range[0] + (ri / max(1, n_rings - 1)) * (v_range[1] - v_range[0])
        bw_list = bone_weights_per_ring[ri]
        s_sum = sum(w for _, w in bw_list) or 1.0
        j_row = np.zeros(4, dtype=np.uint16)
        w_row = np.zeros(4, dtype=np.float32)
        for k, (bname, bwt) in enumerate(bw_list[:4]):
            j_row[k] = BONE_INDEX[bname]
            w_row[k] = bwt / s_sum

        for iu in range(nu):
            u = iu / nu
            ang = u * 2.0 * math.pi
            pleat = 1.0 + pleat_amp * math.sin(ang * pleat_freq) if pleat_freq > 0 else 1.0
            ca, sa = math.cos(ang), math.sin(ang)
            pt = p + right * (rx_list[ri] * pleat * ca) + fwd * (rz_list[ri] * pleat * sa)
            verts.append(pt)
            uvs.append([u, v_val])
            jnts.append(j_row)
            wgts.append(w_row)

    tris = list(_grid_triangles(nu, n_rings, wrap_u=True))
    if cap_start:
        c_idx = len(verts)
        verts.append(points[0])
        uvs.append([0.5, v_range[0]])
        jnts.append(jnts[0])
        wgts.append(wgts[0])
        for iu in range(nu):
            tris.extend([c_idx, iu, (iu + 1) % nu])
    if cap_end:
        c_idx = len(verts)
        base = (n_rings - 1) * nu
        verts.append(points[-1])
        uvs.append([0.5, v_range[1]])
        jnts.append(jnts[base])
        wgts.append(wgts[base])
        for iu in range(nu):
            tris.extend([c_idx, base + (iu + 1) % nu, base + iu])

    return (
        np.array(verts, dtype=np.float32),
        np.array(uvs, dtype=np.float32),
        np.array(jnts, dtype=np.uint16),
        np.array(wgts, dtype=np.float32),
        np.array(tris, dtype=np.uint32),
    )


def _load_zbrush_prop(node_idx: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Load centered normalized triangle mesh (pos, indices) from imported ZBrush sculpt if present."""
    if not IMPORTED_SCULPT_GLB.is_file():
        return None
    b = IMPORTED_SCULPT_GLB.read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    g = json.loads(b[20 : 20 + n])
    bin_off = 20 + n + 8
    nodes = g.get("nodes", [])
    if node_idx >= len(nodes) or "mesh" not in nodes[node_idx]:
        return None
    prim = g["meshes"][nodes[node_idx]["mesh"]]["primitives"][0]

    def read_acc(ai: int) -> np.ndarray:
        acc = g["accessors"][ai]
        bv = g["bufferViews"][acc["bufferView"]]
        off = bin_off + bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        dt = np.float32 if acc["componentType"] == 5126 else (np.uint16 if acc["componentType"] == 5123 else np.uint32)
        sh = {"SCALAR": (1,), "VEC3": (3,), "VEC2": (2,)}[acc["type"]]
        return np.frombuffer(b[off : off + acc["count"] * np.dtype(dt).itemsize * sh[0]], dtype=dt).reshape(
            (acc["count"],) + sh if sh[0] > 1 else (acc["count"],)
        ).copy()

    pos = read_acc(prim["attributes"]["POSITION"])
    idx = read_acc(prim["indices"]) if "indices" in prim else np.arange(len(pos), dtype=np.uint32)
    pos = pos - pos.mean(axis=0, keepdims=True)
    max_r = float(np.max(np.linalg.norm(pos, axis=1))) or 1.0
    pos = pos / max_r
    return pos.astype(np.float32), idx.astype(np.uint32)


def _place_prop_instance(
    prop: tuple[np.ndarray, np.ndarray],
    center: list[float],
    scale: tuple[float, float, float],
    bone_name: str,
    rot_x_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos0, tri0 = prop
    pos = pos0.copy()
    if abs(rot_x_deg) > 1e-3:
        rx = math.radians(rot_x_deg)
        c, s = math.cos(rx), math.sin(rx)
        y_n = pos[:, 1] * c - pos[:, 2] * s
        z_n = pos[:, 1] * s + pos[:, 2] * c
        pos[:, 1], pos[:, 2] = y_n, z_n
    pos[:, 0] *= scale[0]
    pos[:, 1] *= scale[1]
    pos[:, 2] *= scale[2]
    pos += np.array(center, dtype=np.float32)
    n = len(pos)
    uv = np.column_stack([np.clip(0.5 + pos0[:, 0] * 0.4, 0, 1), np.clip(0.5 + pos0[:, 2] * 0.4, 0, 1)]).astype(np.float32)
    j, w = _rigid_weights(n, bone_name)
    return pos, uv, j, w, tri0


# ---------------------------------------------------------------------------
# 4. High-Detail Face/Neck Sculpt + Vectorized 52 ARKit Blendshapes + Eyelashes
# ---------------------------------------------------------------------------
def _compute_arkit_52_deltas(verts: np.ndarray) -> list[np.ndarray]:
    """
    Compute anatomical vertex deltas for ALL 52 Apple ARKit blendshapes on
    any facial skin or eyelash card vertex array cleanly (vectorized NumPy).
    """
    n = len(verts)
    deltas = [np.zeros((n, 3), dtype=np.float32) for _ in range(52)]
    x = verts[:, 0]
    y = verts[:, 1]
    z = verts[:, 2]

    front = np.clip((z - 0.015) / 0.055, 0.0, 1.0)
    upper_face = np.clip((y - 1.390) / 0.045, 0.0, 1.0) * front

    def assign(name: str, dx: Any = 0.0, dy: Any = 0.0, dz: Any = 0.0) -> None:
        m = deltas[ARKIT_INDEX[name]]
        m[:, 0] = dx
        m[:, 1] = dy
        m[:, 2] = dz

    # Helper masks per side ("Left" dancer side = x > 0, "Right" dancer side = x < 0)
    side_L = np.clip(x / 0.015 + 0.5, 0.0, 1.0) * front
    side_R = np.clip(-x / 0.015 + 0.5, 0.0, 1.0) * front
    mouth_env = np.exp(-((x / 0.036) ** 2 + ((y - 1.438) / 0.024) ** 2)) * front
    jaw_env = np.exp(-((x / 0.048) ** 2 + ((y - 1.418) / 0.030) ** 2)) * front * (y < 1.4385)
    upper_lip_mask = mouth_env * np.clip((y - 1.4375) / 0.005, 0.0, 1.0) * np.clip((1.454 - y) / 0.009, 0.0, 1.0)
    lower_lip_mask = mouth_env * np.clip((1.4395 - y) / 0.005, 0.0, 1.0) * np.clip((y - 1.418) / 0.012, 0.0, 1.0)

    # 1. Brows (5)
    brow_c_inner = np.exp(-((np.abs(x) - 0.013) / 0.012) ** 2 - ((y - 1.525) / 0.014) ** 2) * upper_face
    assign("browInnerUp", dy=0.0055 * brow_c_inner, dz=0.0012 * brow_c_inner)
    for tag, sx, s_mask in (("Left", 1.0, side_L), ("Right", -1.0, side_R)):
        bw = np.exp(-(((x - sx * 0.029) / 0.020) ** 2 + ((y - 1.526) / 0.014) ** 2)) * upper_face
        bo = np.exp(-(((x - sx * 0.042) / 0.014) ** 2 + ((y - 1.525) / 0.013) ** 2)) * upper_face
        assign(f"browDown{tag}", dx=-sx * 0.0024 * bw, dy=-0.0044 * bw, dz=0.0010 * bw)
        assign(f"browOuterUp{tag}", dy=0.0050 * bo, dz=0.0008 * bo)

        # 2. Eyes & Eyelids (14)
        dx_e = x - sx * 0.029
        dy_e = y - 1.506
        r_eye = (dx_e / 0.017) ** 2 + (dy_e / 0.012) ** 2
        eye_mask = np.exp(-r_eye) * upper_face
        up_lid = eye_mask * np.clip((dy_e + 0.003) / 0.006, 0.0, 1.0)
        lo_lid = eye_mask * np.clip((-dy_e + 0.002) / 0.006, 0.0, 1.0)
        assign(f"eyeBlink{tag}", dy=-0.0115 * up_lid + 0.0030 * lo_lid, dz=0.0105 * up_lid)
        assign(f"eyeWide{tag}", dy=0.0045 * up_lid - 0.0025 * lo_lid, dz=-0.0015 * up_lid)
        assign(f"eyeSquint{tag}", dy=-0.0020 * up_lid + 0.0042 * lo_lid, dz=0.0018 * lo_lid)
        assign(f"eyeLookUp{tag}", dy=0.0024 * up_lid + 0.0015 * lo_lid)
        assign(f"eyeLookDown{tag}", dy=-0.0028 * up_lid - 0.0012 * lo_lid)
        assign(f"eyeLookIn{tag}", dx=-sx * 0.0014 * eye_mask)
        assign(f"eyeLookOut{tag}", dx=sx * 0.0014 * eye_mask)

        # 3. Cheeks & Nose Sneer (5)
        d_chq = ((x - sx * 0.042) / 0.024) ** 2 + ((y - 1.472) / 0.024) ** 2
        chk_w = np.exp(-d_chq) * front
        assign(f"cheekSquint{tag}", dy=0.0045 * chk_w + 0.0025 * lo_lid, dz=0.0032 * chk_w)
        sneer = np.exp(-(((x - sx * 0.016) / 0.011) ** 2 + ((y - 1.474) / 0.012) ** 2)) * front
        assign(f"noseSneer{tag}", dy=0.0042 * sneer, dz=0.0022 * sneer)

        # 4. Per-side Mouth Expressions (12)
        corner = mouth_env * np.clip((sx * x - 0.004) / 0.018, 0.0, 1.0)
        assign(f"mouthSmile{tag}", dx=sx * 0.0048 * corner, dy=0.0062 * corner + 0.0020 * chk_w, dz=-0.0012 * corner + 0.0020 * chk_w)
        assign(f"mouthFrown{tag}", dx=sx * 0.0015 * corner, dy=-0.0052 * corner, dz=-0.0010 * corner)
        assign(f"mouthDimple{tag}", dx=sx * 0.0028 * corner, dz=-0.0022 * corner)
        assign(f"mouthStretch{tag}", dx=sx * 0.0058 * corner, dy=-0.0008 * corner, dz=-0.0010 * corner)
        assign(f"mouthPress{tag}", dy=-0.0022 * upper_lip_mask * s_mask + 0.0022 * lower_lip_mask * s_mask, dz=-0.0012 * mouth_env * s_mask)
        assign(f"mouthUpperUp{tag}", dy=0.0045 * upper_lip_mask * s_mask, dz=0.0005 * upper_lip_mask * s_mask)
        assign(f"mouthLowerDown{tag}", dy=-0.0052 * lower_lip_mask * s_mask, dz=0.0005 * lower_lip_mask * s_mask)

    cheek_both = (np.exp(-(((x - 0.042) / 0.026) ** 2 + ((y - 1.462) / 0.026) ** 2)) + np.exp(-(((x + 0.042) / 0.026) ** 2 + ((y - 1.462) / 0.026) ** 2))) * front
    assign("cheekPuff", dx=np.sign(x) * 0.0065 * cheek_both, dz=0.0085 * cheek_both)

    # 5. Jaw (4) & Central Mouth Shapes (12)
    assign("jawOpen", dy=-0.0135 * jaw_env - 0.0085 * lower_lip_mask)
    assign("jawForward", dz=0.0070 * jaw_env)
    assign("jawLeft", dx=0.0065 * jaw_env)
    assign("jawRight", dx=-0.0065 * jaw_env)

    puck_w = np.exp(-((x / 0.024) ** 2 + ((y - 1.438) / 0.016) ** 2)) * front
    assign("mouthPucker", dx=-x * 0.28 * puck_w, dz=0.0065 * puck_w)
    assign("mouthFunnel", dx=-x * 0.14 * puck_w, dy=0.0032 * upper_lip_mask - 0.0040 * lower_lip_mask, dz=0.0055 * puck_w)
    assign("mouthClose", dy=-0.0028 * upper_lip_mask + 0.0035 * lower_lip_mask)
    assign("mouthLeft", dx=0.0055 * mouth_env)
    assign("mouthRight", dx=-0.0055 * mouth_env)
    assign("mouthRollUpper", dy=-0.0022 * upper_lip_mask, dz=-0.0042 * upper_lip_mask)
    assign("mouthRollLower", dy=0.0024 * lower_lip_mask, dz=-0.0042 * lower_lip_mask)
    assign("mouthShrugUpper", dy=0.0038 * upper_lip_mask, dz=0.0022 * upper_lip_mask)
    assign("mouthShrugLower", dy=0.0040 * lower_lip_mask, dz=0.0022 * lower_lip_mask)
    assign("tongueOut", dy=-0.0055 * lower_lip_mask, dz=-0.0018 * lower_lip_mask)

    return deltas


def build_head_and_neck(skin_face_part: MeshPart, eyelash_part: MeshPart, teeth_part: MeshPart) -> None:
    """Build front-dense high-resolution human head/neck + 52 ARKit morphs + teeth + 3D lash cards."""
    nu, nv = 104, 86
    y_min, y_max = 1.245, 1.620
    verts = np.zeros((nv * nu, 3), dtype=np.float32)
    uvs = np.zeros((nv * nu, 2), dtype=np.float32)
    jnts = np.zeros((nv * nu, 4), dtype=np.uint16)
    wgts = np.zeros((nv * nu, 4), dtype=np.float32)

    b_chest = BONE_INDEX["chest"]
    b_neck = BONE_INDEX["neck"]
    b_head = BONE_INDEX["head"]

    for iv in range(nv):
        v_t = iv / (nv - 1)
        y = y_max - v_t * (y_max - y_min)

        if y >= 1.404:
            h_norm = np.clip((y - 1.508) / 0.112, -1.0, 1.0)
            dome = math.sqrt(max(1e-5, 1.0 - h_norm * h_norm))
            rx_head, rz_head, zc_head = 0.075 * dome, 0.090 * dome, 0.004
            if y < 1.486:
                jaw_s = 0.5 * (1.0 - math.cos(math.pi * (1.486 - y) / 0.082))
                rx_base = rx_head * (1.0 - jaw_s) + 0.046 * jaw_s
                rz_base = rz_head * (1.0 - jaw_s) + 0.047 * jaw_s
                z_center = zc_head * (1.0 - jaw_s) + (-0.002) * jaw_s
            else:
                rx_base, rz_base, z_center = rx_head, rz_head, zc_head
        else:
            n_t = (1.404 - y) / 0.159
            rx_base = 0.046 + 0.088 * (n_t ** 1.75)
            rz_base = 0.047 + 0.044 * (n_t ** 1.45)
            z_center = -0.002 + 0.008 * n_t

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
            # Front-biased angle concentration (~2x vertex density across front facial features!)
            s = (iu / nu) * 2.0 - 1.0  # -1..+1
            theta = math.copysign(math.pi * (abs(s) ** 1.45), s)
            u_tex = 0.5 + theta / (2.0 * math.pi)
            st, ct = math.sin(theta), math.cos(theta)

            x = rx_base * st
            z = z_center + rz_base * ct

            if ct > 0.1 and y > 1.395:
                front_w = min(1.0, (ct - 0.1) / 0.45)
                # Cheekbones & orbital fullness
                for sx in (-1.0, 1.0):
                    d_cb = ((x - sx * 0.040) / 0.022) ** 2 + ((y - 1.482) / 0.020) ** 2
                    z += 0.0058 * math.exp(-d_cb) * front_w
                # Nose bridge, tip & alar wings
                d_bridge = (x / 0.0072) ** 2 + max(0.0, abs(y - 1.492) - 0.022) ** 2 / (0.010 ** 2)
                z += 0.0148 * math.exp(-d_bridge) * front_w
                d_tip = (x / 0.0088) ** 2 + ((y - 1.472) / 0.0085) ** 2
                z += 0.0086 * math.exp(-d_tip) * front_w
                for sx in (-1.0, 1.0):
                    d_wing = ((x - sx * 0.0105) / 0.0055) ** 2 + ((y - 1.468) / 0.0055) ** 2
                    z += 0.0046 * math.exp(-d_wing) * front_w
                # Deep orbital socket + almond eyelid rim + inner tear-caruncle recess
                for sx in (-1.0, 1.0):
                    dx_e = x - sx * 0.029
                    dy_e = y - 1.506
                    r_sock = (dx_e / 0.021) ** 2 + (dy_e / 0.015) ** 2
                    z -= 0.0024 * math.exp(-r_sock * 1.1) * front_w
                    et = dx_e / 0.0165
                    up_lim = 0.0074 * math.sqrt(max(0.0, 1.0 - et * et))
                    lo_lim = -0.0052 * math.sqrt(max(0.0, 1.0 - et * et))
                    if abs(et) < 1.10:
                        if lo_lim < dy_e < up_lim:
                            z = min(z, 0.063)
                        rim_d = min(abs(dy_e - up_lim), abs(dy_e - lo_lim))
                        z += 0.0052 * math.exp(-(rim_d / 0.0025) ** 2) * front_w
                # Cupid's bow lips + subtle mouth cavity recess along center seam
                lt = x / 0.022
                if abs(lt) < 1.35:
                    l_env = math.exp(-max(0.0, abs(lt) - 0.8) ** 2 / 0.08)
                    cupid = 0.0016 * math.cos(lt * math.pi * 2.0) * (abs(lt) < 0.7)
                    d_up = ((y - (1.4415 - cupid)) / 0.0032) ** 2
                    d_lo = ((y - 1.4345) / 0.0038) ** 2
                    d_sm = ((y - 1.4382) / 0.0012) ** 2
                    z += (0.0070 * math.exp(-d_up) + 0.0078 * math.exp(-d_lo) - 0.0050 * math.exp(-d_sm)) * l_env * front_w
                # Chin softness
                d_chin = (x / 0.018) ** 2 + ((y - 1.412) / 0.012) ** 2
                z += 0.0065 * math.exp(-d_chin) * front_w

            verts[idx] = [x, y, z]
            uvs[idx] = [u_tex, v_t]
            for k, (bi, bw) in enumerate(jw[:4]):
                jnts[idx, k] = bi
                wgts[idx, k] = bw

    tri = _grid_triangles(nu, nv, wrap_u=True)
    morphs_52 = _compute_arkit_52_deltas(verts)
    skin_face_part.add(verts, uvs, jnts, wgts, tri, morphs=morphs_52)

    # Inner Oral Cavity + Upper/Lower Ivory Teeth Strip (strictly behind closed lips z=0.0505)
    oral_pts = [np.array([0.0, y, 0.044]) for y in np.linspace(1.430, 1.446, 5)]
    ov, ouv, oj, ow, otri = _loft_chain(
        oral_pts,
        [0.010, 0.013, 0.014, 0.013, 0.010],
        [0.0025, 0.0030, 0.0032, 0.0030, 0.0025],
        [[("head", 1.0)] for _ in range(5)],
        v_range=(0.1, 0.9),
        nu=18,
        cap_start=True,
        cap_end=True,
    )
    teeth_part.add(ov, ouv, oj, ow, otri)

    # 3D Curved Feathered Eyelash Alpha Cards (upper & lower lashes with matching 52 ARKit morphs!)
    for sx in (-1.0, 1.0):
        # Upper lash ribbon arching gracefully out from upper eyelid margin
        lash_nu, lash_nv = 14, 3
        lv, luv = [], []
        for ir in range(lash_nv):
            rt = ir / (lash_nv - 1)  # 0 (eyelid root) -> 1 (lifted lash curl tip)
            for ic in range(lash_nu):
                ct_u = ic / (lash_nu - 1)
                et = (ct_u * 2.0 - 1.0) * 1.02
                lx = sx * 0.029 + et * 0.0162
                arc_y = 1.506 + 0.0085 * math.sqrt(max(0.0, 1.0 - et * et))
                arc_z = 0.0755 + 0.0125 * math.sqrt(max(0.0, 1.0 - et * et))
                # Curl outward & slightly up toward winged outer corner
                flare_x = sx * 0.0022 * rt * max(0.0, sx * et + 0.4)
                lv.append([lx + flare_x, arc_y + rt * 0.0038, arc_z + rt * 0.0058])
                luv.append([ct_u if sx > 0 else (1.0 - ct_u), 1.0 - rt * 0.90])
        lv_arr = np.array(lv, dtype=np.float32)
        lj, lw = _rigid_weights(len(lv_arr), "head")
        ltri = _grid_triangles(lash_nu, lash_nv, wrap_u=False)
        eyelash_part.add(lv_arr, np.array(luv, dtype=np.float32), lj, lw, ltri, morphs=_compute_arkit_52_deltas(lv_arr))


# ---------------------------------------------------------------------------
# 5. Full Sculpted Body, Layered Hair Alpha Cards, Silk Costume, Jewelry
# ---------------------------------------------------------------------------
def build_all_parts() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    skin_face = MeshPart("HumanFaceAndNeck", material_idx=0, n_morphs=52)
    eyelashes = MeshPart("EyelashCards", material_idx=9, n_morphs=52)

    skin_body = MeshPart("HumanBody", material_idx=1)
    eyeballs = MeshPart("Eyeballs", material_idx=2)
    teeth = MeshPart("TeethOral", material_idx=10)
    silk = MeshPart("CrimsonSilk", material_idx=3)
    zari = MeshPart("GoldZari", material_idx=4)
    gold = MeshPart("TempleJewelry", material_idx=5)
    hair = MeshPart("Hair", material_idx=6)
    hair_cards = MeshPart("HairCards", material_idx=8)
    jasmine = MeshPart("JasmineGajra", material_idx=7)
    ruby = MeshPart("RubyAccents", material_idx=11)

    jhumka_prop = _load_zbrush_prop(44)      # ZBrush sculpted Jhumka bell (Circle.001)
    medallion_prop = _load_zbrush_prop(42)   # ZBrush flat temple Kempu medallion (Plane.003)

    # A. Head/Neck + Teeth + 3D Eyeballs & Ears + Eyelash Alpha Cards
    build_head_and_neck(skin_face, eyelashes, teeth)
    for side in ("L", "R"):
        sx = 1.0 if side == "L" else -1.0
        eyeballs.add(*_uv_sphere([sx * 0.029, 1.506, 0.0715], 0.0135, 0.0135, 0.0135, f"eye_{side}", nu=24, nv=18))
        skin_body.add(*_uv_sphere([sx * 0.071, 1.498, 0.002], 0.009, 0.020, 0.012, "head", nu=12, nv=10))

    # B. Bare Midriff & Clavicle Sculpt Hints (waist y=0.875..1.065)
    midriff_pts = [np.array([0.0, y, 0.004]) for y in np.linspace(0.875, 1.065, 8)]
    midriff_bw = []
    for y in np.linspace(0.875, 1.065, 8):
        if y < 0.96:
            midriff_bw.append([("spine", (y - 0.875) / 0.085), ("hips", 1.0 - (y - 0.875) / 0.085)])
        else:
            midriff_bw.append([("chest", (y - 0.96) / 0.105), ("spine", 1.0 - (y - 0.96) / 0.105)])
    skin_body.add(*_loft_chain(
        midriff_pts,
        [0.132, 0.122, 0.112, 0.106, 0.107, 0.112, 0.119, 0.126],
        [0.095, 0.088, 0.081, 0.077, 0.078, 0.082, 0.087, 0.092],
        midriff_bw, v_range=(0.1, 0.5), nu=32,
    ))

    # C. Crimson Silk Blouse + Scooped Front Neckline + Gold Zari Borders
    blouse_ys = np.linspace(1.045, 1.316, 12)
    blouse_pts = [np.array([0.0, y, 0.008 + 0.009 * math.sin((y - 1.045) * 9.0)]) for y in blouse_ys]
    blouse_rx = [0.125, 0.129, 0.136, 0.143, 0.148, 0.148, 0.147, 0.152, 0.161, 0.168, 0.158, 0.118]
    blouse_rz = [0.090, 0.094, 0.101, 0.112, 0.120, 0.119, 0.114, 0.106, 0.098, 0.090, 0.081, 0.068]
    blouse_bw = [[("chest", float(np.clip((y - 1.045) / 0.14, 0.0, 1.0))), ("spine", float(1.0 - np.clip((y - 1.045) / 0.14, 0.0, 1.0)))] for y in blouse_ys]
    bv, buv, bj, bw, btri = _loft_chain(blouse_pts, blouse_rx, blouse_rz, blouse_bw, v_range=(0.0, 1.0), nu=40, cap_end=False)
    scoop_verts = bv.copy()
    for vi in range(len(scoop_verts)):
        vx, vy, vz = scoop_verts[vi]
        if vy > 1.250 and vz > 0.01:
            top_w = np.clip((vy - 1.250) / 0.066, 0.0, 1.0) ** 1.3
            front_c = max(0.0, 1.0 - (abs(vx) / 0.092) ** 2)
            scoop_verts[vi, 1] -= 0.048 * top_w * front_c
    silk.add(scoop_verts, buv, bj, bw, btri)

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
        neck_border_pts.append(np.array([nx, 1.314 - 0.048 * front_c, 0.012 + math.cos(ang) * 0.072]))
    zari.add(*_loft_chain(neck_border_pts, [0.006] * 25, [0.004] * 25, [[("chest", 0.92), ("neck", 0.08)] for _ in range(25)], nu=10, cap_start=True, cap_end=True))

    # D. Arms, Spherical Deltoid Caps, Gold Zari Cuffs & 5-Fingered Hands
    for side in ("L", "R"):
        sx = 1.0 if side == "L" else -1.0
        sh_p = np.array([sx * 0.158, 1.300, 0.000])
        el_p = np.array([sx * 0.348, 1.135, 0.005])
        wr_p = np.array([sx * 0.518, 0.988, 0.010])
        fwd_arm = (wr_p - sh_p) / np.linalg.norm(wr_p - sh_p)

        silk.add(*_uv_sphere(sh_p.tolist(), 0.055, 0.053, 0.051, f"upperArm_{side}", nu=18, nv=14))
        sl_pts = [sh_p + (el_p - sh_p) * f for f in (0.04, 0.14, 0.25, 0.35)]
        silk.add(*_loft_chain(sl_pts, [0.052, 0.050, 0.047, 0.045], [0.050, 0.048, 0.045, 0.043], [[(f"upperArm_{side}", 1.0)] for _ in range(4)], nu=22))
        zari_sl_pts = [sh_p + (el_p - sh_p) * f for f in (0.33, 0.44)]
        zari.add(*_loft_chain(zari_sl_pts, [0.046, 0.044], [0.044, 0.042], [[(f"upperArm_{side}", 1.0)], [(f"upperArm_{side}", 1.0)]], nu=22))

        arm_fracs = [0.22, 0.44, 0.68, 0.90, 1.0, 1.12, 1.35, 1.62, 1.88, 2.00]
        arm_pts, arm_bw = [], []
        for f in arm_fracs:
            if f <= 1.0:
                p = sh_p + (el_p - sh_p) * f
                bw = [(f"upperArm_{side}", 1.0 - (f - 0.85) / 0.30), (f"forearm_{side}", (f - 0.85) / 0.30)] if f > 0.85 else [(f"upperArm_{side}", 1.0)]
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
        skin_body.add(*_loft_chain(
            arm_pts,
            [0.040, 0.039, 0.038, 0.034, 0.032, 0.033, 0.032, 0.028, 0.024, 0.022],
            [0.039, 0.038, 0.037, 0.033, 0.031, 0.032, 0.031, 0.026, 0.021, 0.017],
            arm_bw, v_range=(0.05, 0.65), nu=20, cap_start=True, cap_end=True,
        ))

        for off in (-0.014, -0.024):
            bp = wr_p + fwd_arm * off
            gold.add(*_loft_chain([bp - fwd_arm * 0.004, bp + fwd_arm * 0.004], [0.027, 0.027], [0.022, 0.022], [[(f"forearm_{side}", 1.0)], [(f"forearm_{side}", 1.0)]], nu=18))

        palm_norm = np.array([0.0, 0.0, 1.0])
        lat = np.cross(palm_norm, fwd_arm)
        lat /= np.linalg.norm(lat)
        if sx < 0:
            lat = -lat
        palm_pts = [wr_p - fwd_arm * 0.004, wr_p + fwd_arm * 0.022, wr_p + fwd_arm * 0.048, wr_p + fwd_arm * 0.070]
        palm_bw = [[(f"hand_{side}", 0.7), (f"forearm_{side}", 0.3)]] + [[(f"hand_{side}", 1.0)] for _ in range(3)]
        skin_body.add(*_loft_chain(palm_pts, [0.022, 0.030, 0.033, 0.028], [0.015, 0.014, 0.012, 0.010], palm_bw, v_range=(0.30, 0.88), nu=16, cap_start=True, cap_end=True))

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
            f_pts, f_rx, f_rz = [cur - fdir * 0.006], [r_base], [r_base * 0.85]
            f_bw = [[(f"hand_{side}", 0.5), (f"{fname}1_{side}", 0.5)]]
            for j, slen in enumerate(seg_lens, start=1):
                cur = cur + fdir * slen
                f_pts.append(cur)
                taper = 1.0 - 0.14 * j
                f_rx.append(r_base * taper)
                f_rz.append(r_base * 0.82 * taper)
                b_prev = f"{fname}{j-1}_{side}" if j > 1 else f"hand_{side}"
                f_bw.append([(f"{fname}{j}_{side}", 0.75), (b_prev, 0.25)])
            skin_body.add(*_loft_chain(f_pts, f_rx, f_rz, f_bw, v_range=(0.55, 0.96), nu=12, cap_start=True, cap_end=True))

    # E. Pleated Silk Dhoti Pants, Zari Ankle Cuffs, Ghungroos & Bare Alta Feet
    pelvis_pts = [np.array([0.0, y, 0.002]) for y in np.linspace(0.71, 0.89, 6)]
    silk.add(*_loft_chain(
        pelvis_pts,
        [0.192, 0.184, 0.172, 0.158, 0.144, 0.133],
        [0.132, 0.128, 0.120, 0.112, 0.102, 0.095],
        [[("hips", 1.0)] for _ in range(6)], nu=36, pleat_amp=0.025, pleat_freq=10,
    ))

    for side in ("L", "R"):
        sx = 1.0 if side == "L" else -1.0
        hp = np.array([sx * 0.095, 0.840, 0.000])
        kn = np.array([sx * 0.095, 0.455, 0.005])
        an = np.array([sx * 0.095, 0.075, -0.010])

        leg_fracs = [0.02, 0.18, 0.38, 0.62, 0.86, 1.0, 1.15, 1.38, 1.62, 1.78]
        leg_pts, leg_bw = [], []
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
        silk.add(*_loft_chain(
            leg_pts,
            [0.068, 0.094, 0.104, 0.094, 0.078, 0.068, 0.066, 0.060, 0.048, 0.042],
            [0.066, 0.090, 0.098, 0.088, 0.074, 0.066, 0.064, 0.058, 0.046, 0.040],
            leg_bw, nu=24, pleat_amp=0.055, pleat_freq=8,
        ))

        cuff_pts = [kn + (an - kn) * f for f in (0.77, 0.83, 0.88)]
        zari.add(*_loft_chain(cuff_pts, [0.044, 0.042, 0.040], [0.042, 0.040, 0.038], [[(f"shin_{side}", 1.0)] for _ in range(3)], nu=20))

        for row_f, bell_r in ((0.895, 0.0082), (0.922, 0.0085), (0.948, 0.0080)):
            gp = kn + (an - kn) * row_f
            for bi in range(14):
                ang = (bi / 14) * 2.0 * math.pi + (0.2 if row_f > 0.91 else 0.0)
                gold.add(*_uv_sphere([float(gp[0] + math.cos(ang) * 0.041), float(gp[1]), float(gp[2] + math.sin(ang) * 0.041)], bell_r, bell_r, bell_r, f"shin_{side}", nu=10, nv=8))

        skin_body.add(*_loft_chain(
            [kn + (an - kn) * f for f in (0.88, 0.95, 1.00)],
            [0.034, 0.032, 0.030], [0.033, 0.031, 0.030],
            [[(f"shin_{side}", 1.0)], [(f"shin_{side}", 0.7), (f"foot_{side}", 0.3)], [(f"foot_{side}", 1.0)]],
            v_range=(0.15, 0.65), nu=16,
        ))
        foot_pts = [np.array([sx * 0.095, 0.058, -0.025]), np.array([sx * 0.095, 0.035, 0.020]), np.array([sx * 0.095, 0.020, 0.072]), np.array([sx * 0.095, 0.014, 0.116])]
        foot_bw = [
            [(f"foot_{side}", 1.0)],
            [(f"foot_{side}", 0.90), (f"toe_{side}", 0.10)],
            [(f"foot_{side}", 0.45), (f"toe_{side}", 0.55)],
            [(f"toe_{side}", 1.0)],
        ]
        skin_body.add(*_loft_chain(foot_pts, [0.030, 0.032, 0.035, 0.026], [0.025, 0.026, 0.019, 0.012], foot_bw, v_range=(0.55, 0.98), nu=16, cap_start=True, cap_end=True))

    # F. Central Pleated Visiri Fan with Spring-Bone Lower Hem (visiri_L / visiri_C / visiri_R)
    fan_cols, fan_rows = 37, 20
    f_verts = np.zeros((fan_rows * fan_cols, 3), dtype=np.float32)
    f_uvs = np.zeros((fan_rows * fan_cols, 2), dtype=np.float32)
    f_jnts = np.zeros((fan_rows * fan_cols, 4), dtype=np.uint16)
    f_wgts = np.zeros((fan_rows * fan_cols, 4), dtype=np.float32)
    f_tris_crimson, f_tris_zari = [], []

    b_hips = BONE_INDEX["hips"]
    b_thL, b_thR = BONE_INDEX["thigh_L"], BONE_INDEX["thigh_R"]
    b_shL, b_shR = BONE_INDEX["shin_L"], BONE_INDEX["shin_R"]
    b_vL, b_vC, b_vR = BONE_INDEX["visiri_L"], BONE_INDEX["visiri_C"], BONE_INDEX["visiri_R"]

    for ir in range(fan_rows):
        vt = ir / (fan_rows - 1)
        y = 0.870 - vt * 0.650
        half_w = 0.075 + vt * 0.165
        pleat_depth = 0.004 + vt * 0.018
        for ic in range(fan_cols):
            ut = ic / (fan_cols - 1)
            s_u = ut * 2.0 - 1.0
            x = s_u * half_w
            pleat_wave = math.sin(s_u * math.pi * 11.0)
            arc_z = 0.112 + 0.028 * (1.0 - s_u * s_u) + vt * 0.018 + pleat_depth * pleat_wave
            idx = ir * fan_cols + ic
            f_verts[idx] = [x, y, arc_z]
            f_uvs[idx] = [ut, vt]

            # Spring bone weight kicks in smoothly over lower 50% of pleats so stamps snap silk!
            w_spring = float(np.clip((vt - 0.45) / 0.55, 0.0, 1.0)) * 0.42
            w_struct = 1.0 - w_spring
            w_hips = max(0.0, 1.0 - vt * 1.45) * w_struct
            w_legs = w_struct - w_hips
            side_L = 0.5 + 0.5 * s_u
            side_R = 1.0 - side_L
            shin_frac = float(np.clip((vt - 0.55) / 0.45, 0.0, 1.0))
            thigh_frac = 1.0 - shin_frac
            b_spring = b_vC if abs(s_u) < 0.34 else (b_vL if s_u > 0 else b_vR)
            j_row = [b_hips, b_thL if side_L >= side_R else b_thR, b_shL if side_L >= side_R else b_shR, b_spring]
            w_row = [w_hips, w_legs * thigh_frac, w_legs * shin_frac, w_spring]
            f_jnts[idx] = j_row
            f_wgts[idx] = w_row

    for ir in range(fan_rows - 1):
        vt_mid = (ir + 0.5) / (fan_rows - 1)
        for ic in range(fan_cols - 1):
            ut_mid = (ic + 0.5) / (fan_cols - 1)
            a, b = ir * fan_cols + ic, ir * fan_cols + ic + 1
            c, d = (ir + 1) * fan_cols + ic, (ir + 1) * fan_cols + ic + 1
            target = f_tris_zari if ((vt_mid > 0.56) or (abs(ut_mid - 0.5) < 0.11)) else f_tris_crimson
            target.extend([a, c, b, b, c, d])

    silk.add(f_verts, f_uvs, f_jnts, f_wgts, np.array(f_tris_crimson, dtype=np.uint32))
    zari.add(f_verts.copy(), f_uvs.copy(), f_jnts.copy(), f_wgts.copy(), np.array(f_tris_zari, dtype=np.uint32))

    # G. Oddiyanam Waistband (with grafted ZBrush center medallions) + Kasu Mala + Haram
    belt_pts = [np.array([0.0, 0.870, 0.002]), np.array([0.0, 0.895, 0.003])]
    gold.add(*_loft_chain(belt_pts, [0.138, 0.136], [0.100, 0.098], [[("hips", 1.0)], [("hips", 1.0)]], nu=32))
    for i in range(-4, 5):
        ang = i * 0.34
        mx, mz = math.sin(ang) * 0.140, math.cos(ang) * 0.104 + 0.002
        if i == 0 and medallion_prop is not None:
            gold.add(*_place_prop_instance(medallion_prop, [mx, 0.876, mz + 0.002], (0.024, 0.024, 0.016), "hips", rot_x_deg=90.0))
        else:
            gold.add(*_uv_sphere([mx, 0.876, mz], 0.017, 0.020, 0.007, "hips", nu=14, nv=10))
        if i % 2 == 0:
            ruby.add(*_uv_sphere([mx, 0.876, mz + 0.007], 0.0055, 0.0055, 0.003, "hips", nu=8, nv=8))

    for bi in range(15):
        ang = ((bi / 14.0) - 0.5) * math.pi * 1.1
        gold.add(*_uv_sphere([math.sin(ang) * 0.058, 1.345, math.cos(ang) * 0.056 + 0.004], 0.0085, 0.010, 0.006, "neck", nu=10, nv=8))
    haram_pts = [np.array([((k / 14.0) * 2.0 - 1.0) * 0.072, 1.155 + 0.165 * (((k / 14.0) * 2.0 - 1.0) ** 2), 0.118 * math.cos(((k / 14.0) * 2.0 - 1.0) * 0.55) + 0.012 * (1.0 - ((k / 14.0) * 2.0 - 1.0) ** 2)]) for k in range(15)]
    gold.add(*_loft_chain(haram_pts, [0.0085] * 15, [0.007] * 15, [[("chest", 1.0)] for _ in range(15)], nu=10, cap_start=True, cap_end=True))
    if medallion_prop is not None:
        gold.add(*_place_prop_instance(medallion_prop, [0.0, 1.148, 0.131], (0.022, 0.022, 0.012), "chest", rot_x_deg=90.0))
    else:
        gold.add(*_uv_sphere([0.0, 1.148, 0.130], 0.014, 0.018, 0.007, "chest", nu=12, nv=10))
    ruby.add(*_uv_sphere([0.0, 1.148, 0.137], 0.0065, 0.0065, 0.004, "chest", nu=10, nv=8))

    # H. Hair Cap + Layered PNG Alpha Strand Cards + Kondai + Jasmine Gajra + Spring Jhumkas & 3-Bone Jadai Braid
    hair_nu, hair_nv = 44, 24
    h_verts, h_uvs = [], []
    for iv in range(hair_nv):
        phi = (iv / (hair_nv - 1)) * (math.pi * 0.66)
        sp, cp = math.sin(phi), math.cos(phi)
        for iu in range(hair_nu):
            theta = ((iu / hair_nu) - 0.5) * 2.0 * math.pi
            st, ct = math.sin(theta), math.cos(theta)
            front_lift = 0.056 * max(0.0, ct) ** 1.15 + 0.012 * math.exp(-((theta / 0.22) ** 2))
            y = 1.514 + 0.114 * cp + front_lift * (phi / (math.pi * 0.66))
            h_verts.append([0.0755 * sp * st, y, 0.002 + 0.0915 * sp * ct])
            h_uvs.append([iu / hair_nu, iv / (hair_nv - 1)])
    h_verts_arr = np.array(h_verts, dtype=np.float32)
    h_j, h_w = _rigid_weights(len(h_verts_arr), "head")
    hair.add(h_verts_arr, np.array(h_uvs, dtype=np.float32), h_j, h_w, _grid_triangles(hair_nu, hair_nv, wrap_u=True))

    # Layered translucent hair strand alpha cards framing forehead temples, sideburns & crown wisps
    for sx in (-1.0, 1.0):
        for layer_off in (0.0015, 0.0045):
            hc_nu, hc_nv = 10, 6
            hcv, hcuv = [], []
            for ir in range(hc_nv):
                rt = ir / (hc_nv - 1)  # 0 (crown) -> 1 (temple/ear wisp tip)
                for ic in range(hc_nu):
                    ut = ic / (hc_nu - 1)
                    ang = sx * (0.14 + ut * 1.18)
                    rx_c = 0.076 + layer_off + 0.004 * rt
                    rz_c = 0.092 + layer_off + 0.003 * rt
                    cy_c = 1.608 - rt * 0.088 + 0.016 * math.cos(ang * 1.4)
                    hcv.append([rx_c * math.sin(ang), cy_c, 0.002 + rz_c * math.cos(ang)])
                    hcuv.append([ut, rt])
            hc_arr = np.array(hcv, dtype=np.float32)
            hcj, hcw = _rigid_weights(len(hc_arr), "head")
            hair_cards.add(hc_arr, np.array(hcuv, dtype=np.float32), hcj, hcw, _grid_triangles(hc_nu, hc_nv, wrap_u=False))

    # Kondai crown bun & dense Jasmine Gajra crown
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
            bx, bz = math.sin(ang) * rrad, cz + math.cos(ang) * rrad
            if bz > 0.036 and ry < 1.612:
                continue
            r_bud = float(rng_g.uniform(0.013, 0.016))
            jasmine.add(*_uv_sphere([bx, ry + float(rng_g.uniform(-0.0025, 0.0025)), bz], r_bud, r_bud * 0.90, r_bud, "head", nu=8, nv=6))
    for sx in (-1.0, 1.0):
        for k in range(6):
            t = k / 5.0
            jasmine.add(*_uv_sphere([sx * (0.072 + 0.011 * math.sin(t * math.pi)), 1.562 - t * 0.058, 0.008 - t * 0.036], 0.013, 0.012, 0.012, "head", nu=8, nv=6))
        ruby.add(*_uv_sphere([sx * 0.075, 1.530, -0.018], 0.016, 0.024, 0.015, "head", nu=10, nv=8))

    # Nethi Chutti, Surya/Chandra + Spring-rigged ZBrush Jhumka Bells
    gold.add(*_uv_sphere([0.0, 1.552, 0.074], 0.008, 0.011, 0.005, "head", nu=12, nv=10))
    ruby.add(*_uv_sphere([0.0, 1.551, 0.079], 0.004, 0.004, 0.003, "head", nu=8, nv=8))
    gold.add(*_loft_chain([np.array([0.0, 1.558, 0.072]), np.array([0.0, 1.595, 0.048]), np.array([0.0, 1.618, 0.010])], [0.0035] * 3, [0.003] * 3, [[("head", 1.0)] for _ in range(3)], nu=8))
    gold.add(*_uv_sphere([-0.036, 1.568, 0.056], 0.011, 0.011, 0.004, "head", nu=12, nv=10))
    gold.add(*_uv_sphere([0.036, 1.568, 0.056], 0.011, 0.008, 0.004, "head", nu=12, nv=10))
    for side, sx in (("L", 1.0), ("R", -1.0)):
        gold.add(*_uv_sphere([sx * 0.076, 1.488, 0.002], 0.008, 0.008, 0.006, "head", nu=10, nv=8))
        if jhumka_prop is not None:
            gold.add(*_place_prop_instance(jhumka_prop, [sx * 0.080, 1.470, 0.002], (0.016, 0.018, 0.016), f"jhumka_{side}"))
        else:
            gold.add(*_loft_chain([np.array([sx * 0.080, 1.480, 0.002]), np.array([sx * 0.081, 1.462, 0.002])], [0.005, 0.013], [0.005, 0.013], [[(f"jhumka_{side}", 1.0)] for _ in range(2)], nu=12, cap_end=True))
        jasmine.add(*_uv_sphere([sx * 0.081, 1.454, 0.002], 0.0045, 0.0045, 0.0045, f"jhumka_{side}", nu=8, nv=8))

    # 4-Segment Whip-Chain Jadai Braid (braid -> braid_1 -> braid_2 -> braid_3)
    braid_pts = [np.array([0.0, 1.420 - i * 0.078, -0.072 - i * 0.004]) for i in range(6)]
    braid_rx = [0.024, 0.021, 0.018, 0.015, 0.012, 0.009]
    braid_chains = [
        [("head", 0.55), ("braid", 0.45)],
        [("braid", 0.70), ("braid_1", 0.30)],
        [("braid_1", 0.75), ("braid_2", 0.25)],
        [("braid_2", 0.75), ("braid_3", 0.25)],
        [("braid_2", 0.25), ("braid_3", 0.75)],
        [("braid_3", 1.0)],
    ]
    hair.add(*_loft_chain(braid_pts, braid_rx, braid_rx, braid_chains, nu=14, cap_end=True))
    braid_seg_bones = ["braid", "braid_1", "braid_2", "braid_3"]
    for i in range(1, 5):
        bp = braid_pts[i]
        jasmine.add(*_uv_sphere([float(bp[0]), float(bp[1]), float(bp[2] - braid_rx[i] - 0.003)], 0.013, 0.010, 0.006, braid_seg_bones[min(i - 1, 3)], nu=10, nv=8))
    for sx in (-1.0, 1.0):
        tp = braid_pts[-1]
        hair.add(*_uv_sphere([sx * 0.011, float(tp[1] - 0.025), float(tp[2])], 0.011, 0.014, 0.011, "braid_3", nu=10, nv=8))
        gold.add(*_uv_sphere([sx * 0.011, float(tp[1] - 0.012), float(tp[2])], 0.007, 0.006, 0.007, "braid_3", nu=8, nv=8))

    head_parts = [p.finalize() for p in (skin_face, eyelashes)]
    body_parts = [p.finalize() for p in (skin_body, eyeballs, teeth, silk, zari, gold, hair, hair_cards, jasmine, ruby)]
    return head_parts, body_parts


# ---------------------------------------------------------------------------
# 6. Binary GLB 2.0 Serializer (Split DancerHead + DancerBody Cleanly)
# ---------------------------------------------------------------------------
def build_glb(out_path: Path) -> None:
    head_parts, body_parts = build_all_parts()

    textures_png = [
        ("skin_face", make_skin_face_texture()),
        ("skin_body", make_skin_body_texture()),
        ("eye", make_eye_texture()),
        ("silk", make_silk_texture()),
        ("zari", make_zari_texture()),
        ("jewelry", make_jewelry_texture()),
        ("silk_nrm", make_silk_normal_map()),
        ("hair_card", make_hair_card_texture()),
        ("eyelash_card", make_eyelash_card_texture()),
        ("teeth_oral", make_teeth_oral_texture()),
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
        acc: dict[str, Any] = {"bufferView": bv_idx, "componentType": comp_type, "count": int(arr.shape[0]), "type": acc_type}
        if with_minmax:
            acc["min"] = [float(x) for x in np.min(arr, axis=0)]
            acc["max"] = [float(x) for x in np.max(arr, axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    for idx, (tname, png_data) in enumerate(textures_png):
        bv_idx = append_bytes(png_data, target=None)
        images.append({"bufferView": bv_idx, "mimeType": "image/png", "name": tname})
        textures.append({"sampler": 0, "source": idx})

    materials = [
        {"name": "SkinFace", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.01, "roughnessFactor": 0.56}, "emissiveFactor": [0.060, 0.046, 0.035]},
        {"name": "SkinBody", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}, "metallicFactor": 0.01, "roughnessFactor": 0.52}, "emissiveFactor": [0.058, 0.044, 0.034]},
        {"name": "Eye", "pbrMetallicRoughness": {"baseColorTexture": {"index": 2}, "metallicFactor": 0.04, "roughnessFactor": 0.08}, "emissiveFactor": [0.12, 0.11, 0.10]},
        {"name": "CrimsonSilk", "doubleSided": True, "pbrMetallicRoughness": {"baseColorTexture": {"index": 3}, "metallicFactor": 0.08, "roughnessFactor": 0.42}, "normalTexture": {"index": 6, "scale": 0.65}},
        {"name": "GoldZari", "doubleSided": True, "pbrMetallicRoughness": {"baseColorTexture": {"index": 4}, "metallicFactor": 0.78, "roughnessFactor": 0.26}, "normalTexture": {"index": 6, "scale": 0.45}},
        {"name": "TempleGold", "pbrMetallicRoughness": {"baseColorTexture": {"index": 5}, "metallicFactor": 0.86, "roughnessFactor": 0.22}},
        {"name": "Hair", "doubleSided": True, "pbrMetallicRoughness": {"baseColorFactor": [0.04, 0.03, 0.045, 1.0], "metallicFactor": 0.04, "roughnessFactor": 0.50}},
        {"name": "Jasmine", "pbrMetallicRoughness": {"baseColorFactor": [0.98, 0.96, 0.90, 1.0], "metallicFactor": 0.01, "roughnessFactor": 0.54}},
        {"name": "HairCards", "doubleSided": True, "alphaMode": "BLEND", "pbrMetallicRoughness": {"baseColorTexture": {"index": 7}, "metallicFactor": 0.03, "roughnessFactor": 0.46}},
        {"name": "EyelashCards", "doubleSided": True, "alphaMode": "BLEND", "pbrMetallicRoughness": {"baseColorTexture": {"index": 8}, "metallicFactor": 0.02, "roughnessFactor": 0.42}},
        {"name": "TeethOral", "pbrMetallicRoughness": {"baseColorTexture": {"index": 9}, "metallicFactor": 0.02, "roughnessFactor": 0.28}, "emissiveFactor": [0.06, 0.055, 0.05]},
        {"name": "RubyAccent", "pbrMetallicRoughness": {"baseColorFactor": [0.64, 0.06, 0.13, 1.0], "metallicFactor": 0.22, "roughnessFactor": 0.24}},
    ]

    inv_bind_mats = np.zeros((len(BONE_DEFS), 4, 4), dtype=np.float32)
    for i, (_, _, wpos) in enumerate(BONE_DEFS):
        m = np.eye(4, dtype=np.float32)
        m[0, 3], m[1, 3], m[2, 3] = -wpos[0], -wpos[1], -wpos[2]
        inv_bind_mats[i] = m.T
    ibm_acc = add_accessor(inv_bind_mats.reshape(len(BONE_DEFS), 16), 5126, "MAT4")

    # Nodes: 0 = DancerRoot, 1 = DancerHeadMesh, 2 = DancerBodyMesh, 3.. = Skeleton Bones
    bone_node_start = 3
    nodes: list[dict[str, Any]] = [
        {"name": "DancerRoot", "children": [1, 2, bone_node_start]},
        {"name": "DancerHeadMesh", "mesh": 0, "skin": 0},
        {"name": "DancerBodyMesh", "mesh": 1, "skin": 0},
    ]
    children_map: dict[int, list[int]] = {i: [] for i in range(len(BONE_DEFS))}
    for i, (_, pname, _) in enumerate(BONE_DEFS):
        if pname is not None:
            children_map[BONE_INDEX[pname]].append(bone_node_start + i)
    for i, (bname, pname, wpos) in enumerate(BONE_DEFS):
        rel = wpos if pname is None else [wpos[k] - BONE_DEFS[BONE_INDEX[pname]][2][k] for k in range(3)]
        nd: dict[str, Any] = {"name": bname, "translation": [round(float(x), 5) for x in rel]}
        if children_map[i]:
            nd["children"] = children_map[i]
        nodes.append(nd)

    def encode_prims(part_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prims = []
        for part in part_list:
            prim: dict[str, Any] = {
                "attributes": {
                    "POSITION": add_accessor(part["positions"], 5126, "VEC3", target=34962, with_minmax=True),
                    "NORMAL": add_accessor(part["normals"], 5126, "VEC3", target=34962),
                    "TEXCOORD_0": add_accessor(part["uvs"], 5126, "VEC2", target=34962),
                    "JOINTS_0": add_accessor(part["joints"], 5123, "VEC4", target=34962),
                    "WEIGHTS_0": add_accessor(part["weights"], 5126, "VEC4", target=34962),
                },
                "indices": add_accessor(part["indices"], 5125, "SCALAR", target=34963),
                "material": part["material"],
            }
            if part["morphs"]:
                prim["targets"] = [
                    {"POSITION": add_accessor(delta, 5126, "VEC3", target=34962, with_minmax=True)}
                    for delta in part["morphs"]
                ]
            prims.append(prim)
        return prims

    meshes = [
        {"name": "DancerHeadARKit52", "primitives": encode_prims(head_parts), "extras": {"targetNames": list(ARKIT_52_NAMES)}},
        {"name": "DancerBodyCostume", "primitives": encode_prims(body_parts)},
    ]

    gltf = {
        "asset": {"version": "2.0", "generator": "nritya-human-dancer-builder-v2"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "meshes": meshes,
        "skins": [{"name": "DancerSkeleton", "inverseBindMatrices": ibm_acc, "skeleton": bone_node_start, "joints": [bone_node_start + i for i in range(len(BONE_DEFS))]}],
        "materials": materials,
        "textures": textures,
        "images": images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 33071}],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "buffers": [{"byteLength": byte_offset}],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_chunk = json_bytes + b" " * ((-len(json_bytes)) % 4)
    bin_data = b"".join(bin_chunks)
    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_data)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total_len))
        fh.write(struct.pack("<II", len(json_chunk), 0x4E4F534A))
        fh.write(json_chunk)
        fh.write(struct.pack("<II", len(bin_data), 0x004E4942))
        fh.write(bin_data)

    all_p = head_parts + body_parts
    print(f"Wrote {out_path} ({total_len / 1024:.1f} KB, {sum(len(p['positions']) for p in all_p)} verts, {sum(len(p['indices']) // 3 for p in all_p)} tris, {len(BONE_DEFS)} bones, {len(ARKIT_52_NAMES)} ARKit morphs)")


if __name__ == "__main__":
    build_glb(OUT_GLB)
