"""Compose labelled Phase 3E visual comparison contact sheets."""
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(r"D:\dance clone")
SHOTS = ROOT / "data" / "tmp" / "experimental" / "phase3e" / "shots"
OUT_DIR = ROOT / "data" / "blender" / "experimental" / "phase3e"


def build_grid(items: list[tuple[str, str]], cols: int, cell_w: int, cell_h: int, out_name: str) -> str:
    rows = (len(items) + cols - 1) // cols
    pad = 14
    title_h = 26
    canvas_w = cols * (cell_w + pad) + pad
    canvas_h = rows * (cell_h + title_h + pad) + pad
    sheet = Image.new("RGB", (canvas_w, canvas_h), (14, 12, 10))
    draw = ImageDraw.Draw(sheet)

    for idx, (label, filename) in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + title_h + pad)
        img = Image.open(SHOTS / filename).convert("RGB")
        scale = min(cell_w / img.width, cell_h / img.height)
        nw, nh = max(1, int(img.width * scale)), max(1, int(img.height * scale))
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        ox = x0 + (cell_w - nw) // 2
        oy = y0 + title_h + (cell_h - nh) // 2
        sheet.paste(resized, (ox, oy))
        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h + title_h], outline=(78, 65, 48), width=1)
        draw.text((x0 + 6, y0 + 6), label, fill=(244, 203, 114))

    out_path = OUT_DIR / out_name
    sheet.save(out_path, optimize=True)
    return str(out_path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    poses_and_clips = [
        ("L01 Neutral Stand", "pose_L01_neutral.png"),
        ("U01 Neutral A-Pose", "pose_U01_apose.png"),
        ("U04 Shoulder 140 PSD", "pose_U04_shoulder_140.png"),
        ("U09 Pataka Mudra", "pose_U09_pataka.png"),
        ("U10 Tripataka Mudra", "pose_U10_tripataka.png"),
        ("U11 Anjali Clasp", "pose_U11_anjali.png"),
        ("L02 Araimandi", "pose_L02_araimandi.png"),
        ("L03 Deep Araimandi", "pose_L03_deep_araimandi.png"),
        ("L05 Demi-Pointe", "pose_L05_demipointe.png"),
        ("L07 Single-Leg Stance", "pose_L07_singleleg.png"),
        ("L09 Jump Takeoff", "pose_L09_jumptakeoff.png"),
        ("L10 Jump Landing", "pose_L10_jumplanding.png"),
        ("Clip 01 Nattadavu", "clip_01_nattadavu.png"),
        ("Clip 02 Kudithu Mettu", "clip_02_kudithu.png"),
        ("Clip 03 Thaiyathaihi", "clip_03_thaiyathaihi.png"),
        ("Clip 04 Srija Jathi", "clip_04_srija.png"),
    ]
    b1 = build_grid(poses_and_clips, cols=4, cell_w=420, cell_h=265, out_name="phase3e_visual_poses_and_clips.png")

    responsive = [
        ("Desktop 1920x1080", "resp_1920x1080.png"),
        ("Desktop 1440x900", "resp_1440x900.png"),
        ("Laptop 1366x768", "resp_1366x768.png"),
        ("Compact 1024x768", "resp_1024x768.png"),
        ("Tablet 768x1024", "resp_768x1024.png"),
        ("Mobile 390x844", "resp_390x844.png"),
        ("Mobile 360x800", "resp_360x800.png"),
    ]
    b2 = build_grid(responsive, cols=4, cell_w=380, cell_h=300, out_name="phase3e_responsive_board.png")

    quality_fallback = [
        ("HIGH Profile (2048px Shadow + Physical)", "quality_high.png"),
        ("LOW Profile (Standard Mat + 0.75 DPR + Contact)", "quality_low.png"),
        ("Fallback 67-Bone Production Rig (404 GLB)", "fallback_67_missing_glb.png"),
    ]
    b3 = build_grid(quality_fallback, cols=3, cell_w=480, cell_h=300, out_name="phase3e_quality_and_fallback_board.png")
    print("BOARDS_OK:", b1, b2, b3)


if __name__ == "__main__":
    main()

