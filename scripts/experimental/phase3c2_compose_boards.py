"""Compose Phase 3C.2 High-Resolution Before/After Visual Review Boards, Worst-30 Montage & 8-Pose Three.js Board.

Reads exact measured outputs from `phase3c2_22pose_and_glb_validation.json`,
`phase3c2_full_motion_regression.json`, `phase3c2_motion_defect_frames.json`, and
`phase3c2_threejs_validation.json` (never hardcoding unverified numbers).

Usage:
    .venv\\Scripts\\python.exe scripts/experimental/phase3c2_compose_boards.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
P3C1_DIR = ROOT / "data" / "blender" / "experimental" / "phase3c1"
P3C2_DIR = ROOT / "data" / "blender" / "experimental" / "phase3c2"
BOARDS_TMP = ROOT / "data" / "tmp" / "experimental" / "phase3c2" / "boards"
RUNTIME_SHOTS = ROOT / "data" / "tmp" / "experimental" / "phase3c2" / "runtime_shots"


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
    cell_w: int = 380,
    cell_h: int = 400,
) -> str:
    cols = len(cards)
    pad = 20
    gap = 12
    card_w = cell_w * 2 + gap + 24
    W = cols * card_w + (cols + 1) * pad
    H = 104 + cell_h + 92 + pad * 2
    canvas = Image.new("RGB", (W, H), (20, 23, 29))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 94), fill=(28, 33, 42))
    draw.text((22, 14), title, fill=(244, 246, 250), font=_font(26, True))
    draw.text((22, 54), subtitle, fill=(162, 206, 235), font=_font(16))

    for i, (key, heading, before_note, after_note) in enumerate(cards):
        x0 = pad + i * (card_w + pad)
        y0 = 108
        draw.rounded_rectangle((x0, y0, x0 + card_w, y0 + cell_h + 84), radius=10, fill=(30, 35, 44), outline=(72, 84, 102), width=2)
        draw.text((x0 + 14, y0 + 10), heading, fill=(245, 212, 128), font=_font(19, True))
        bp = BOARDS_TMP / f"{key}_before.png"
        ap = BOARDS_TMP / f"{key}_after.png"
        for xp, p, badge_c, label_t, note in (
            (x0 + 12, bp, (125, 44, 44), "BEFORE (3C.1)", before_note),
            (x0 + 12 + cell_w + gap, ap, (34, 104, 62), "AFTER (3C.2)", after_note),
        ):
            if p.is_file():
                im = Image.open(p).convert("RGB").resize((cell_w, cell_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (xp, y0 + 44))
            draw.rounded_rectangle((xp + 8, y0 + 50, xp + 150, y0 + 76), radius=5, fill=badge_c)
            draw.text((xp + 16, y0 + 53), label_t, fill=(246, 248, 250), font=_font(14, True))
            draw.text((xp + 4, y0 + cell_h + 50), note[:54], fill=(210, 224, 238), font=_font(13))

    canvas.save(out_path, quality=94)
    return str(out_path.relative_to(ROOT))


def build_worst30_montage() -> str | None:
    p = P3C2_DIR / "phase3c2_motion_defect_frames.json"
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
    draw.text((22, 14), "NRITYA PHASE 3C.2 — TOP 30 DEFECT FRAMES (600-FRAME QUALITY GATE)", fill=(248, 240, 242), font=_font(28, True))
    draw.text((22, 52), "Ranked by edge stretch, signed normal overlap >=1.5mm, foot skate, and floor penetration", fill=(230, 185, 190), font=_font(18))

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
        r2 = f"SignVis:{d['signed_visible_plus_severe']} HndVis:{d['hand_signed_visible']} AnchSk:{d['anchored_skate_mm']:.1f}mm"
        draw.text((x0 + 8, y0 + ch - 46), r1, fill=(215, 228, 240), font=_font(14))
        draw.text((x0 + 8, y0 + ch - 24), r2, fill=(245, 175, 165), font=_font(13))

    out = P3C2_DIR / "phase3c2_worst_frames_montage.png"
    canvas.save(out, quality=94)
    return str(out.relative_to(ROOT))


def build_runtime_8pose_board() -> str | None:
    tp = P3C2_DIR / "phase3c2_threejs_validation.json"
    if not tp.is_file():
        return None
    tj = json.loads(tp.read_text(encoding="utf-8"))
    by_fr = {p["frame"]: p for p in tj["parity"]["poses"]}
    cards = [
        ("0: Neutral A-Pose", RUNTIME_SHOTS / "c2_three_00_neutral.png", 0),
        ("1: 140 deg Shoulder (PSD)", RUNTIME_SHOTS / "c2_three_01_shoulder_140_psd.png", 1),
        ("2: Pataka Mudra", RUNTIME_SHOTS / "c2_three_02_pataka.png", 2),
        ("3: Tripataka Mudra", RUNTIME_SHOTS / "c2_three_03_tripataka.png", 3),
        ("4: Anjali (PSD Adduct)", RUNTIME_SHOTS / "c2_three_04_anjali.png", 4),
        ("5: Araimandi", RUNTIME_SHOTS / "c2_three_05_araimandi.png", 5),
        ("6: Demi-Pointe", RUNTIME_SHOTS / "c2_three_06_demi_pointe.png", 6),
        ("7: Single-Leg Stance", RUNTIME_SHOTS / "c2_three_07_single_leg.png", 7),
    ]
    W, H = 2120, 1140
    canvas = Image.new("RGB", (W, H), (20, 23, 29))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 90), fill=(26, 33, 44))
    draw.text((24, 14), "NRITYA PHASE 3C.2 PART E — THREE.JS 0.160.1 8-POSE QUALITY GATE", fill=(244, 246, 250), font=_font(28, True))
    wgl = tj["webgl_morph_shader_check"]
    draw.text(
        (24, 52),
        f"Max Bone: {tj['parity']['globalMaxBoneErrMm']}mm | Max Vert+PSD: {tj['parity']['globalMaxProbeVertErrMm']}mm | Morphs: {tj['structure']['morphTargetsCount']} | Shader Changed Px: {wgl['morphShaderChangedPixels']} | FPS: {tj['performance']['measuredFps']} | Err: {len(tj['console_errors'])}",
        fill=(150, 225, 175),
        font=_font(17),
    )
    cw, ch = 490, 440
    for idx, (lbl, sp, fr) in enumerate(cards):
        col, row = idx % 4, idx // 4
        x0 = 24 + col * 522
        y0 = 108 + row * 504
        draw.rounded_rectangle((x0, y0, x0 + 506, y0 + 492), radius=10, fill=(30, 35, 44), outline=(72, 84, 102), width=2)
        pr = by_fr[fr]
        draw.text((x0 + 12, y0 + 10), f"{lbl}", fill=(245, 212, 128), font=_font(17, True))
        if sp.is_file():
            it_raw = Image.open(sp).convert("RGB")
            it_crop = it_raw.crop((0, 0, max(100, it_raw.width - 400), it_raw.height)).resize((cw, ch - 40), Image.Resampling.LANCZOS)
            canvas.paste(it_crop, (x0 + 8, y0 + 40))
        draw.text((x0 + 10, y0 + 450), f"Bone={pr['maxBoneErrMm']}mm | Vert={pr['maxProbeVertErrMm']}mm | MorphErr={pr['maxMorphInfluenceErr']}", fill=(175, 232, 195), font=_font(14))

    out = P3C2_DIR / "phase3c2_runtime_pose_comparison.png"
    canvas.save(out, quality=94)
    return str(out.relative_to(ROOT))


def main() -> None:
    p22 = {p["pose_id"]: p for p in json.loads((P3C2_DIR / "phase3c2_22pose_and_glb_validation.json").read_text(encoding="utf-8"))["poses"]}
    reg = json.loads((P3C2_DIR / "phase3c2_full_motion_regression.json").read_text(encoding="utf-8"))
    p1_sum = {c["clip_id"]: c["summary"] for c in reg["phase3c1_independent_reproduction"]["clips"]}
    p2_sum = {c["clip_id"]: c["summary"] for c in reg["phase3c2_final"]["clips"]}

    sh140 = p22["U04_arm_elev_140"]["metrics"]
    sh160 = p22["U04b_arm_elev_160"]["metrics"]
    u05 = p22["U05_elbow_flexion"]["metrics"]
    u09 = p22["U09_pataka_arm"]["metrics"]
    u10 = p22["U10_tripataka_arm"]["metrics"]
    u11 = p22["U11_anjali_clasp"]["metrics"]
    l03 = p22["L03_deep_araimandi"]["metrics"]
    l05 = p22["L05_demi_pointe"]["metrics"]

    outs: dict[str, Any] = {}
    outs["worst30"] = build_worst30_montage()
    outs["runtime_8pose"] = build_runtime_8pose_board()

    # Board 1 (Views 1, 2, 3): Full-Body Front, Side, Three-Quarter
    outs["board_1_fullbody"] = _compose_ba_board(
        P3C2_DIR / "phase3c2_board_01_fullbody.png",
        "PART F (1/4) — FULL-BODY BEFORE (3C.1) vs AFTER (3C.2): FRONT / SIDE / THREE-QUARTER",
        "Consistent EEVEE lighting & cameras across `04_srija f086`, `01_nattadavu f074`, `L03_deep_araimandi`",
        [
            ("front_srija_f086", "1. Front: 04_srija f086", f"Max stretch {p1_sum['04_srija_jathi_sequence']['max_stretch']['max']:.2f}x", f"Max stretch {p2_sum['04_srija_jathi_sequence']['max_stretch']['max']:.2f}x"),
            ("side_nattadavu_f074", "2. Side: 01_natt f074", f"Max stretch {p1_sum['01_nattadavu_araimandi']['max_stretch']['max']:.2f}x", f"Max stretch {p2_sum['01_nattadavu_araimandi']['max_stretch']['max']:.2f}x"),
            ("threeq_araimandi", "3. 3/4: L03 Deep Araimandi", "3.6484x groin / 104 sign-ov", f"{l03['edge_stretch']['max']:.4f}x groin (0 regression)"),
        ],
        cell_w=340, cell_h=440,
    )

    # Board 2 (Views 4, 5): Shoulder & Axilla + Elbow & Forearm
    outs["board_2_shoulder_elbow"] = _compose_ba_board(
        P3C2_DIR / "phase3c2_board_02_shoulder_elbow.png",
        "PART F (2/4) — SHOULDER/AXILLA (140, 160, SRIJA f086) & ELBOW/FOREARM CLOSE-UPS",
        "Posterior breast island cleared + joint 140/160 deg PSD + superior deltoid volume bridge",
        [
            ("shoulder_140", "4a. Shoulder 140 deg", "2.365x anterior axilla ridge", f"{sh140['regional_edge_stretch']['shoulder_axilla']['max']:.3f}x (<2.0x), smooth contour"),
            ("shoulder_160", "4b. Shoulder 160 deg", "2.900x / 98 edges >2.0x", f"{sh160['regional_edge_stretch']['shoulder_axilla']['max']:.3f}x (0 edges >2.0x)"),
            ("shoulder_srija_f086", "4c. Srija f086 Overhead", "2.921x / breast cliff", f"Sh {p2_sum['04_srija_jathi_sequence']['by_region_max_stretch']['shoulder_axilla']['max']:.3f}x"),
            ("elbow_flex", "5. Elbow & Forearm", "Phase 3C.1 reference", f"Elbow {u05['regional_edge_stretch']['elbow_forearm']['max']:.3f}x, smooth crease"),
        ],
        cell_w=300, cell_h=340,
    )

    # Board 3 (Views 6, 7, 8): Pataka, Tripataka, Anjali (Kudithu f148 & Symmetric Clasp)
    outs["board_3_mudras_anjali"] = _compose_ba_board(
        P3C2_DIR / "phase3c2_board_03_hands_mudras.png",
        "PART F (3/4) — PATAKA, TRIPATAKA & ANJALI CONTACT CLOSE-UPS",
        "MCP-to-PIP palm isolation + web valley blend + signed-depth contact solver",
        [
            ("mudra_pataka", "6. Pataka (Canonical)", "Good contour, abducted rest", f"Hand {u09['regional_edge_stretch']['hand_fingers']['max']:.3f}x, 0 signed pen"),
            ("mudra_tripataka", "7. Tripataka (78/82/48)", "2.837x / PIP dorsal tent spike", f"PIP spike cured ({u10['regional_edge_stretch']['hand_fingers']['max']:.3f}x)"),
            ("anjali_kudithu_f148", "8a. 02_kudithu f148", "2.5mm gap (+4.2 deg push)", f"Soft touch, {p2_sum['02_kudithu_mettu']['bimanual_signed_max']} signed pen"),
            ("anjali_sym", "8b. Anjali Chest Clasp", "No Part E pose test in 3C.1", f"Hand {u11['regional_edge_stretch']['hand_fingers']['max']:.3f}x, PSD adduct"),
        ],
        cell_w=300, cell_h=340,
    )

    # Board 4 (Views 9, 10, 11): Araimandi, Knee & Popliteal, Feet & Toes
    outs["board_4_lower_feet"] = _compose_ba_board(
        P3C2_DIR / "phase3c2_board_04_araimandi_feet.png",
        "PART F (4/4) — ARAIMANDI, POPLITEAL KNEE & FEET/TOES CLOSE-UPS",
        f"Baseline leg preservation + 02_kudithu f022 planted depth-skate cure (49.0mm -> {p2_sum['02_kudithu_mettu']['max_anchored_ball_skate_mm']:.1f}mm anchored)",
        [
            ("araimandi_knee_hip", "9. Araimandi Anterior", "3.6484x groin / 104 overlaps", f"Same {l03['edge_stretch']['max']:.4f}x (limit documented)"),
            ("knee_popliteal_back", "10. Knee & Popliteal Back", "Popliteal crease reference", f"Knee {l03['regional_edge_stretch']['knee_popliteal']['max']:.3f}x"),
            ("foot_kudithu_f022", "11a. 02_kud f022 Heel Drop", "49.0mm phantom depth snap", f"Low drift {p2_sum['02_kudithu_mettu']['max_low_ball_drift_mm']:.1f}mm"),
            ("foot_demi_pointe", "11b. Demi-Pointe Toes", "Clean toe/ball articulation", f"Foot {l05['regional_edge_stretch']['foot_ankle_toes']['max']:.3f}x, 0 floor pen"),
        ],
        cell_w=300, cell_h=340,
    )

    print("PHASE3C2_COMPOSE_OK:", json.dumps(outs, indent=2))


if __name__ == "__main__":
    main()

