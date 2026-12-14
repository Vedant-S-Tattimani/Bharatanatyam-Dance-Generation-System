"""Compose Part D & E High-Resolution Visual Evidence Contact Sheets & Before/After Boards.

Uses `.venv` Pillow (`13.0.0`) after Blender renders individual PNGs via
`phase3c1_validate_all.py --render` and `phase3c1_render_boards.py`:
  - `data/blender/experimental/phase3c1/phase3c1_worst_frames_montage.png`
  - `data/blender/experimental/phase3c1/phase3c1_board_fullbody_views.png`
  - `data/blender/experimental/phase3c1/phase3c1_board_shoulder_elbow.png`
  - `data/blender/experimental/phase3c1/phase3c1_board_hands_mudras.png`
  - `data/blender/experimental/phase3c1/phase3c1_board_lower_feet.png`
  - `data/blender/experimental/phase3c1/phase3c1_runtime_pose_comparison.png`

Usage:
    .venv\\Scripts\\python.exe scripts/experimental/phase3c1_compose_boards.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
PHASE3C1_DIR = ROOT / "data" / "blender" / "experimental" / "phase3c1"
BOARDS_TMP = ROOT / "data" / "tmp" / "experimental" / "phase3c1" / "boards"
RUNTIME_SHOTS = ROOT / "data" / "tmp" / "experimental" / "phase3c1" / "runtime_shots"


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


def _compose_ba_board(
    out_path: Path,
    title: str,
    subtitle: str,
    cards: list[tuple[str, str, str, str]],
    cell_w: int = 440,
    cell_h: int = 460,
) -> str:
    cols = len(cards)
    pad = 22
    gap = 14
    card_w = cell_w * 2 + gap + 24
    W = cols * card_w + (cols + 1) * pad
    H = 104 + cell_h + 92 + pad * 2
    canvas = Image.new("RGB", (W, H), (20, 23, 29))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 94), fill=(28, 33, 42))
    draw.text((22, 14), title, fill=(244, 246, 250), font=_font(28, True))
    draw.text((22, 54), subtitle, fill=(162, 206, 235), font=_font(17))

    for i, (key, heading, before_note, after_note) in enumerate(cards):
        x0 = pad + i * (card_w + pad)
        y0 = 108
        draw.rounded_rectangle((x0, y0, x0 + card_w, y0 + cell_h + 84), radius=10, fill=(30, 35, 44), outline=(72, 84, 102), width=2)
        draw.text((x0 + 14, y0 + 10), heading, fill=(245, 212, 128), font=_font(20, True))
        bp = BOARDS_TMP / f"{key}_before.png"
        ap = BOARDS_TMP / f"{key}_after.png"
        for tag, xp, p, badge_c, label_t, note in (
            ("before", x0 + 12, bp, (125, 44, 44), "BEFORE (3C / 4.2)", before_note),
            ("after", x0 + 12 + cell_w + gap, ap, (34, 104, 62), "AFTER (3C.1)", after_note),
        ):
            if p.is_file():
                im = Image.open(p).convert("RGB").resize((cell_w, cell_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (xp, y0 + 44))
            draw.rounded_rectangle((xp + 8, y0 + 50, xp + 188, y0 + 76), radius=5, fill=badge_c)
            draw.text((xp + 16, y0 + 53), label_t, fill=(246, 248, 250), font=_font(14, True))
            draw.text((xp + 4, y0 + cell_h + 50), note[:56], fill=(210, 224, 238), font=_font(14))

    canvas.save(out_path, quality=94)
    return str(out_path.relative_to(ROOT))


def build_worst30_montage() -> str | None:
    p = PHASE3C1_DIR / "phase3c1_motion_defect_frames.json"
    if not p.is_file():
        return None
    top30 = json.loads(p.read_text(encoding="utf-8"))["top_30"]
    cols, rows = 6, 5
    cw, ch, pad = 380, 520, 14
    W = cols * cw + (cols + 1) * pad
    H = 96 + rows * ch + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (20, 23, 28))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 86), fill=(36, 26, 30))
    draw.text((22, 14), "NRITYA PHASE 3C.1 — TOP 30 REMAINING DEFECT FRAMES (600-FRAME REGRESSION)", fill=(248, 240, 242), font=_font(28, True))
    draw.text((22, 52), "Post-refinement worst frames: groin/araimandi fold, intra-hand grazing, zero floor penetration", fill=(230, 185, 190), font=_font(18))

    for i, d in enumerate(top30[:30]):
        r, c = divmod(i, cols)
        x0 = pad + c * (cw + pad)
        y0 = 96 + pad + r * (ch + pad)
        draw.rounded_rectangle((x0, y0, x0 + cw, y0 + ch), radius=8, fill=(32, 35, 42), outline=(140, 75, 85), width=2)
        ip = ROOT / d["render_path"]
        if ip.is_file():
            im = Image.open(ip).convert("RGB").resize((cw - 12, ch - 86), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0 + 6, y0 + 34))
        short_clip = d["clip_id"].split("_", 1)[0] + "_" + d["clip_id"].split("_")[1][:6]
        draw.text((x0 + 10, y0 + 8), f"#{d['rank']} {short_clip} f{d['frame']:03d} (S={d['defect_score']:.2f})", fill=(250, 215, 130), font=_font(16, True))
        r1 = f"Str:{d['max_stretch']:.2f} ({d['worst_stretch_region'][:10]}) Cmp:{d['min_compression']:.2f}"
        r2 = f"VisOv:{d['visible_or_severe_overlaps']} HandOv:{d['hand_intersections_ge_0_30mm']} Sk:{d['skate_max_mm']:.1f}mm"
        draw.text((x0 + 8, y0 + ch - 46), r1, fill=(215, 228, 240), font=_font(14))
        draw.text((x0 + 8, y0 + ch - 24), r2, fill=(245, 175, 165), font=_font(13))

    out = PHASE3C1_DIR / "phase3c1_worst_frames_montage.png"
    canvas.save(out, quality=94)
    return str(out.relative_to(ROOT))


def build_runtime_board() -> str | None:
    tp = PHASE3C1_DIR / "phase3c1_threejs_validation.json"
    if not tp.is_file():
        return None
    tj = json.loads(tp.read_text(encoding="utf-8"))
    pairs = [
        ("0. Neutral A-Pose", BOARDS_TMP / "neutral_apose_after.png", RUNTIME_SHOTS / "c1_three_00_neutral.png", 0),
        ("2. Deep Araimandi", BOARDS_TMP / "threeq_araimandi_after.png", RUNTIME_SHOTS / "c1_three_02_deep_araimandi.png", 2),
        ("3. Shoulder 140 PSD", BOARDS_TMP / "shoulder_140_after.png", RUNTIME_SHOTS / "c1_three_03_shoulder_140_psd.png", 3),
        ("6. Demi-Pointe", BOARDS_TMP / "full_demi_pointe_after.png", RUNTIME_SHOTS / "c1_three_06_demi_pointe.png", 6),
    ]
    W, H = 2200, 1260
    canvas = Image.new("RGB", (W, H), (22, 25, 31))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 90), fill=(28, 34, 44))
    draw.text((24, 14), "NRITYA PHASE 3C.1 PART F — BLENDER PSD vs THREE.JS 0.160.1 WEBGL PARITY", fill=(244, 246, 250), font=_font(30, True))
    draw.text((24, 52), f"Max Bone: {tj['parity']['globalMaxBoneErrMm']}mm | Max Vert+Morph: {tj['parity']['globalMaxProbeVertErrMm']}mm | Morphs: {tj['structure']['morphTargetsCount']} | Calls: {tj['performance']['drawCallsPerFrame']} | FPS: {tj['performance']['measuredFps']}", fill=(150, 225, 175), font=_font(18))

    parity_by_frame = {p["frame"]: p for p in tj["parity"]["poses"]}
    cw, ch = 516, 480
    for idx, (label, b_p, t_p, fr) in enumerate(pairs):
        col, row = idx % 2, idx // 2
        x0 = 24 + col * 1084
        y0 = 108 + row * 564
        draw.rounded_rectangle((x0, y0, x0 + 1060, y0 + 544), radius=10, fill=(32, 36, 44), outline=(72, 84, 102), width=2)
        pr = parity_by_frame[fr]
        draw.text((x0 + 16, y0 + 10), f"{label}   |   Bone={pr['maxBoneErrMm']}mm   Vert+PSD={pr['maxProbeVertErrMm']}mm   MorphErr={pr['maxMorphInfluenceErr']}", fill=(242, 206, 120), font=_font(19, True))
        if b_p.is_file():
            ib = Image.open(b_p).convert("RGB").resize((460, ch), Image.Resampling.LANCZOS)
            canvas.paste(ib, (x0 + 14, y0 + 48))
        if t_p.is_file():
            it_raw = Image.open(t_p).convert("RGB")
            it_crop = it_raw.crop((0, 0, it_raw.width - 390, it_raw.height)).resize((556, ch), Image.Resampling.LANCZOS)
            canvas.paste(it_crop, (x0 + 488, y0 + 48))
        draw.rounded_rectangle((x0 + 18, y0 + 52, x0 + 150, y0 + 76), radius=5, fill=(24, 30, 40))
        draw.text((x0 + 26, y0 + 55), "Blender EEVEE", fill=(200, 220, 240), font=_font(15, True))
        draw.rounded_rectangle((x0 + 494, y0 + 52, x0 + 640, y0 + 76), radius=5, fill=(24, 38, 34))
        draw.text((x0 + 502, y0 + 55), "Three.js 0.160.1", fill=(155, 230, 175), font=_font(15, True))

    out = PHASE3C1_DIR / "phase3c1_runtime_pose_comparison.png"
    canvas.save(out, quality=95)
    return str(out.relative_to(ROOT))


def main() -> None:
    outs = {}
    outs["worst30"] = build_worst30_montage()
    outs["fullbody"] = _compose_ba_board(
        PHASE3C1_DIR / "phase3c1_board_fullbody_views.png",
        "PART E — FULL-BODY BEFORE vs AFTER COMPARISON (FRONT / SIDE / THREE-QUARTER)",
        "Matched timestamps, lighting & cameras (`04_srija f086`, `01_nattadavu f074`, `L03_deep_araimandi`)",
        [
            ("front_srija_f086", "Front: 04_srija f086", "Axilla stretch 5.44x, 268 overlaps", "Axilla PSD 2.92x (-46%), smoother silhouette"),
            ("side_nattadavu_f074", "Side: 01_nattadavu f074", "79.2mm TOE_OFF snap skate at z=21mm", "Height-gated peel: <=9.4mm (-88%), grounded stance"),
            ("threeq_araimandi", "3/4: L03 Deep Araimandi", "Deep knee/groin baseline (3.65x)", "Bit-exact preserved (3.65x), zero leg regression"),
        ],
        cell_w=360, cell_h=460,
    )
    outs["shoulder_elbow"] = _compose_ba_board(
        PHASE3C1_DIR / "phase3c1_board_shoulder_elbow.png",
        "PART A & E — SHOULDER AXILLA PSD & ELBOW DEFORMATION CLOSE-UPS",
        "C1 inverse-distance scapulohumeral diffusion + forward-LBS symmetric morph keys (`Basis == 0.0mm`)",
        [
            ("shoulder_140", "Shoulder: U04 140 deg", "Max stretch 4.242x, comp 0.430x", "Max stretch 2.365x (-44%), comp 0.609x, 0 overlap"),
            ("shoulder_srija_f086", "Shoulder: 04_srija f086", "Axilla stretch 5.441x, comp 0.190x", "Axilla stretch 2.921x (-46%), zero shoulder overlap"),
            ("elbow_flex", "Elbow: U05 130 deg Flexion", "Phase 3C flexion reference", "Unchanged flexion silhouette, zero shoulder reg"),
        ],
        cell_w=380, cell_h=380,
    )
    outs["hands_mudras"] = _compose_ba_board(
        PHASE3C1_DIR / "phase3c1_board_hands_mudras.png",
        "PART B & E — BHARATANATYAM MUDRA & ANJALI CONTACT CLOSE-UPS",
        "Thumb-index weight isolation + physiological splay/curl limits + closed-loop bimanual solver",
        [
            ("mudra_pataka", "U09 Pataka Mudra", "132 overlaps (thumb stabbing index)", "0 overlaps (natural radial thumb alignment)"),
            ("mudra_tripataka", "U10 Tripataka Mudra", "348 overlaps (ring punching palm)", "0 overlaps (authentic ring bend preserved)"),
            ("anjali_kudithu_f148", "02_kudithu f148 Anjali", "444 hand / 211 L-R interpenetration", "Clean kissing contact, 0 L-R interpenetration"),
        ],
        cell_w=380, cell_h=380,
    )
    outs["lower_feet"] = _compose_ba_board(
        PHASE3C1_DIR / "phase3c1_board_lower_feet.png",
        "PART C & E — ARAIMANDI HIP/KNEE & FOOT/TOE CONTACT CLOSE-UPS",
        "Height-gated TOE_OFF/LANDING transitions, restored mocap clearance & 0.0mm floor guard",
        [
            ("araimandi_knee_hip", "L03 Araimandi Knee/Hip", "Baseline fold 3.648x, 104 overlaps", "Preserved exactly (3.648x, 0 regression)"),
            ("foot_demi_pointe", "L05 Demi-Pointe Ball/Toe", "Baseline ankle/toe extension", "Preserved clean ball roll & articulation"),
            ("foot_nattadavu_f074", "01_natt f074 TOE_OFF", "79.2mm lateral teleport at z=21mm", "Ball anchored on peel, smooth air swing after lift"),
        ],
        cell_w=380, cell_h=380,
    )
    outs["runtime"] = build_runtime_board()
    print("PHASE3C1_COMPOSE_OK:", json.dumps(outs, indent=2))


if __name__ == "__main__":
    main()
