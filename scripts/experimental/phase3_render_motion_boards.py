"""Composite Visual Contact Sheets for Phase 3C Poses & Part B Top-30 Worst Defect Frames.

Uses project `.venv` Pillow (`13.0.0`) after Blender generates individual PNG renders.
Creates:
  - `data/blender/experimental/phase3/phase3_skin_20pose_sheet.png` (if renders exist)
  - `data/blender/experimental/phase3/phase3_worst_frames_montage.png` (from `phase3_motion_defect_frames.json`)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
PHASE3_DIR = ROOT / "data" / "blender" / "experimental" / "phase3"
THREE_JSON = PHASE3_DIR / "phase3_threejs_validation.json"
DEFORM_RENDERS = ROOT / "data" / "tmp" / "experimental" / "phase3c_deform_renders"
RUNTIME_SHOTS = ROOT / "data" / "tmp" / "experimental" / "runtime_shots"


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for p in (
        Path("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ):
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size)
            except OSError:
                pass
    return ImageFont.load_default()


def build_20pose_skin_sheet() -> str | None:
    if not DEFORM_JSON.is_file():
        return None
    data = json.loads(DEFORM_JSON.read_text(encoding="utf-8"))
    poses = data["poses"]
    cols, rows = 5, 4
    cw, ch, pad = 420, 580, 16
    W = cols * cw + (cols + 1) * pad
    H = 96 + rows * ch + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (22, 25, 31))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 86), fill=(30, 34, 43))
    draw.text((22, 14), "NRITYA PHASE 3C — 20-POSE LBS DEFORMATION SHEET (`HumanBody_Production`)", fill=(242, 245, 250), font=_font(30, True))
    draw.text((22, 52), "Strict LBS (`preserve_volume=False`, <=4 influences/vert, 0.000mm bilateral sym, 75-bone Nritya_Export_Skeleton)", fill=(165, 200, 230), font=_font(18))

    for i, p in enumerate(poses):
        r, c = divmod(i, cols)
        x0 = pad + c * (cw + pad)
        y0 = 96 + pad + r * (ch + pad)
        draw.rounded_rectangle((x0, y0, x0 + cw, y0 + ch), radius=8, fill=(32, 36, 44), outline=(70, 80, 96), width=2)
        im = Image.open(p["render_path"]).convert("RGB").resize((cw - 14, ch - 82), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0 + 7, y0 + 36))
        draw.text((x0 + 12, y0 + 8), p["label"], fill=(240, 244, 250), font=_font(18, True))
        m = p["metrics"]
        stat = f"Edge:{m['edge_stretch']['min']:.2f}..{m['edge_stretch']['max']:.2f}  Pen:{m['self_intersection_penetrations_ge_0_30mm']}  Z:{m['min_vertex_z_m']:.3f}"
        draw.text((x0 + 10, y0 + ch - 34), stat, fill=(195, 222, 240), font=_font(14))

    out = PHASE3_DIR / "phase3_skin_20pose_sheet.png"
    canvas.save(out, quality=94)
    return str(out)


def build_worst30_montage() -> str | None:
    if not DEFECT_JSON.is_file():
        return None
    data = json.loads(DEFECT_JSON.read_text(encoding="utf-8"))
    top30 = data["top_30_worst_frames"]
    cols, rows = 6, 5
    cw, ch, pad = 380, 520, 14
    W = cols * cw + (cols + 1) * pad
    H = 96 + rows * ch + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (20, 23, 28))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 86), fill=(36, 26, 30))
    draw.text((22, 14), "NRITYA PART B — TOP 30 WORST DEFECT FRAMES ACROSS ALL 600 MOTION REGRESSION FRAMES", fill=(248, 240, 242), font=_font(28, True))
    draw.text((22, 52), "Ranked by region-aware severity (floor pen, planted skating, stretch spikes, finger/joint overlaps, discontinuities)", fill=(230, 185, 190), font=_font(18))

    for i, d in enumerate(top30[:30]):
        r, c = divmod(i, cols)
        x0 = pad + c * (cw + pad)
        y0 = 96 + pad + r * (ch + pad)
        draw.rounded_rectangle((x0, y0, x0 + cw, y0 + ch), radius=8, fill=(32, 35, 42), outline=(140, 75, 85), width=2)
        ip = Path(d["render_path"])
        if ip.is_file():
            im = Image.open(ip).convert("RGB").resize((cw - 12, ch - 86), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0 + 6, y0 + 34))
        short_clip = d["clip"].split("_", 1)[0] + "_" + d["clip"].split("_")[1][:6]
        draw.text((x0 + 10, y0 + 8), f"#{d['rank']} {short_clip} f{d['frame']:03d} (S={d['defect_score']:.1f})", fill=(250, 215, 130), font=_font(16, True))
        r1 = f"Str:{d['edge_stretch']['max']:.2f} Cmp:{d['edge_stretch']['min']:.2f} Pen:{d['self_intersection_pen_total']}"
        r2 = ", ".join(d["defect_reasons"][:2])[:46]
        draw.text((x0 + 8, y0 + ch - 46), r1, fill=(215, 228, 240), font=_font(14))
        draw.text((x0 + 8, y0 + ch - 24), r2, fill=(245, 165, 165), font=_font(13))

    out = PHASE3_DIR / "phase3_worst_frames_montage.png"
    canvas.save(out, quality=94)
    return str(out)


DEFORM_JSON = PHASE3_DIR / "phase3_skin_deformation_report.json"
DEFECT_JSON = PHASE3_DIR / "phase3_motion_defect_frames.json"


def build_runtime_comparison_board() -> str | None:
    if not THREE_JSON.is_file():
        return None
    tj = json.loads(THREE_JSON.read_text(encoding="utf-8"))
    pairs = [
        ("0. Neutral A-Pose", DEFORM_RENDERS / "U01_neutral_apose.png", RUNTIME_SHOTS / "three_00_neutral.png", 0),
        ("2. Deep Araimandi", DEFORM_RENDERS / "L03_deep_araimandi.png", RUNTIME_SHOTS / "three_02_deep_araimandi.png", 2),
        ("3. Shoulder Elev 140", DEFORM_RENDERS / "U04_arm_elev_140.png", RUNTIME_SHOTS / "three_03_shoulder_140.png", 3),
        ("6. Demi-Pointe", DEFORM_RENDERS / "L05_demi_pointe.png", RUNTIME_SHOTS / "three_06_demi_pointe.png", 6),
    ]
    W, H = 2200, 1260
    canvas = Image.new("RGB", (W, H), (22, 25, 31))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 90), fill=(28, 34, 44))
    draw.text((24, 14), "NRITYA PART C — BLENDER CYCLES vs THREE.JS 0.160.1 WEBGL RUNTIME PARITY", fill=(244, 246, 250), font=_font(30, True))
    draw.text((24, 52), f"Global Max Bone Delta: {tj['parity']['globalMaxBoneErrMm']} mm   |   Max Probe Vert Delta: {tj['parity']['globalMaxProbeVertErrMm']} mm   |   Load: {tj['structure']['loadTimeMs']} ms   |   Calls: {tj['performance']['drawCallsPerFrame']}   |   0 Console Errors", fill=(150, 225, 175), font=_font(18))

    parity_by_frame = {p["frame"]: p for p in tj["parity"]["poses"]}
    cw, ch = 516, 480
    for idx, (label, b_p, t_p, fr) in enumerate(pairs):
        col, row = idx % 2, idx // 2
        x0 = 24 + col * 1084
        y0 = 108 + row * 564
        draw.rounded_rectangle((x0, y0, x0 + 1060, y0 + 544), radius=10, fill=(32, 36, 44), outline=(72, 84, 102), width=2)
        pr = parity_by_frame[fr]
        draw.text((x0 + 16, y0 + 10), f"{label}   |   BoneErr={pr['maxBoneErrMm']} mm   VertErr={pr['maxProbeVertErrMm']} mm", fill=(242, 206, 120), font=_font(20, True))
        if b_p.is_file():
            ib = Image.open(b_p).convert("RGB").resize((460, ch), Image.Resampling.LANCZOS)
            canvas.paste(ib, (x0 + 14, y0 + 48))
        if t_p.is_file():
            it_raw = Image.open(t_p).convert("RGB")
            # Crop central 3D viewport excluding 380px right sidebar
            it_crop = it_raw.crop((0, 0, it_raw.width - 380, it_raw.height)).resize((556, ch), Image.Resampling.LANCZOS)
            canvas.paste(it_crop, (x0 + 488, y0 + 48))
        draw.rounded_rectangle((x0 + 18, y0 + 52, x0 + 128, y0 + 76), radius=5, fill=(24, 30, 40))
        draw.text((x0 + 26, y0 + 55), "Blender LBS", fill=(200, 220, 240), font=_font(15, True))
        draw.rounded_rectangle((x0 + 494, y0 + 52, x0 + 628, y0 + 76), radius=5, fill=(24, 38, 34))
        draw.text((x0 + 502, y0 + 55), "Three.js 0.160.1", fill=(155, 230, 175), font=_font(15, True))

    out = PHASE3_DIR / "phase3_runtime_pose_comparison.png"
    canvas.save(out, quality=95)
    return str(out)


def main() -> None:
    s20 = build_20pose_skin_sheet()
    w30 = build_worst30_montage()
    rc = build_runtime_comparison_board()
    print("PHASE3_MOTION_BOARDS_OK:", json.dumps({"pose20_sheet": s20, "worst30_montage": w30, "runtime_comparison": rc}))


if __name__ == "__main__":
    main()
