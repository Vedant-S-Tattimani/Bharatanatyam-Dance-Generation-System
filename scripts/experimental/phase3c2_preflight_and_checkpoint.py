"""Phase 3C.2 Step 1 — Protected Baseline Locking, Recovery Checkpoint & Source Video Frame Extraction.

Verifies every Phase 1/2/3A/3B/3C/4.2/3C.1/production baseline against recorded hashes,
writes an immutable `phase3c2_protected_baselines.json`, saves clean recovery checkpoint
copies under `data/blender/experimental/phase3c2/`, extracts timestamp-matched RGB frames
from the 4 original Bharatanatyam recordings, and checks Git status + disk space + processes.

Usage:
    D:\\dance clone\\.venv\\Scripts\\python.exe scripts/experimental/phase3c2_preflight_and_checkpoint.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
MOCAP_DIR = EXP_DIR / "mocap"
P3C1_DIR = EXP_DIR / "phase3c1"
P3C2_DIR = EXP_DIR / "phase3c2"
TMP_SRC_DIR = ROOT / "data" / "tmp" / "experimental" / "phase3c2" / "source_frames"
CHECKPOINT_DIR = P3C2_DIR / "recovery_checkpoint"

IMMUTABLE_BASELINE_FILES = [
    # Production
    "frontend/public/models/natya_dancer.glb",
    "frontend/src/three/dancer3d.js",
    "frontend/assets/dancer3d.js",
    # Phase 1, 2, 3, 4.2
    "data/blender/experimental/bone_mapping_manifest.json",
    "data/blender/experimental/phase1_dancer_apose.blend",
    "data/blender/experimental/phase2_rigged_dancer.blend",
    "data/blender/experimental/phase3/phase3_body.blend",
    "data/blender/experimental/phase3/phase3_rigged_dancer.blend",
    "data/blender/experimental/phase3/phase3_bone_mapping_manifest.json",
    "data/blender/experimental/phase3/phase3_skin_checkpoint_base.blend",
    "data/blender/experimental/phase3/phase3_skinned_dancer.blend",
    "data/blender/experimental/phase3/phase3_skinned_dancer_test.glb",
    "data/blender/experimental/phase3/phase3_skin_deformation_report.json",
    "data/blender/experimental/phase3/phase3_full_motion_regression.json",
    "data/blender/experimental/phase3/phase3_threejs_validation.json",
    "data/blender/experimental/phase4_2_retarget_01_nattadavu_araimandi.blend",
    "data/blender/experimental/phase4_2_retarget_02_kudithu_mettu.blend",
    "data/blender/experimental/phase4_2_retarget_03_thaiyathaihi_combined.blend",
    "data/blender/experimental/phase4_2_retarget_04_srija_jathi_sequence.blend",
    "data/blender/experimental/phase4_2_validation_report.json",
    # Phase 3C.1
    "data/blender/experimental/phase3c1/phase3c1_dancer.blend",
    "data/blender/experimental/phase3c1/phase3c1_dancer_test.glb",
    "data/blender/experimental/phase3c1/phase3c1_retarget_01_nattadavu_araimandi.blend",
    "data/blender/experimental/phase3c1/phase3c1_retarget_02_kudithu_mettu.blend",
    "data/blender/experimental/phase3c1/phase3c1_retarget_03_thaiyathaihi_combined.blend",
    "data/blender/experimental/phase3c1/phase3c1_retarget_04_srija_jathi_sequence.blend",
    "data/blender/experimental/phase3c1/phase3c1_final_report.md",
    "data/blender/experimental/phase3c1/phase3c1_final_report.json",
    "data/blender/experimental/phase3c1/phase3c1_motion_defect_frames.json",
    "data/blender/experimental/phase3c1/phase3c1_full_motion_regression.json",
    "data/blender/experimental/phase3c1/phase3c1_threejs_validation_report.md",
    "data/blender/experimental/phase3c1/phase3c1_threejs_validation.json",
    "data/blender/experimental/phase3c1/phase3c1_dataset_readiness.md",
    "data/blender/experimental/phase3c1/phase3c1_blender_parity_reference.json",
    "data/blender/experimental/phase3c1/phase3c1_20pose_and_glb_validation.json",
    "data/blender/experimental/phase3c1/phase3c1_skin_weights_audit.json",
]

SOURCE_CLIPS = [
    {
        "clip_id": "01_nattadavu_araimandi",
        "mocap_json": MOCAP_DIR / "01_nattadavu_araimandi.json",
        "video_path": ROOT / "data" / "adavus" / "videos" / "Nattadavu1.mp4",
        "key_frames": [0, 72, 74, 128, 129, 130, 148],
        "strips": [("01_araimandi_f70_78", list(range(70, 79))), ("01_strike_f125_133", list(range(125, 134)))],
    },
    {
        "clip_id": "02_kudithu_mettu",
        "mocap_json": MOCAP_DIR / "02_kudithu_mettu.json",
        "video_path": ROOT / "data" / "adavus" / "videos" / "KudithuMettuAdavu1.mp4",
        "key_frames": [18, 20, 21, 22, 23, 25, 27, 38, 40, 72, 73, 142, 143, 146, 148, 149],
        "strips": [
            ("02_foot_event_f18_27", list(range(18, 28))),
            ("02_demipointe_f36_43", list(range(36, 44))),
            ("02_anjali_f140_149", list(range(140, 150))),
        ],
    },
    {
        "clip_id": "03_thaiyathaihi_combined",
        "mocap_json": MOCAP_DIR / "03_thaiyathaihi_combined.json",
        "video_path": ROOT / "data" / "adavus" / "videos" / "ThaiyaThaihi4.mp4",
        "key_frames": [0, 36, 72, 120, 142, 146, 149],
        "strips": [("03_stance_f141_149", list(range(141, 150)))],
    },
    {
        "clip_id": "04_srija_jathi_sequence",
        "mocap_json": MOCAP_DIR / "04_srija_jathi_sequence.json",
        "video_path": Path(
            r"D:\downloads\Fast paced BHARATANATYAM JATHI_ Angayaar kanni Varnam_ jathis_ Srija Ramakrishna_ Arangetram_720p.mp4"
        ),
        "key_frames": [18, 37, 84, 85, 86, 87, 88, 124, 125, 126, 142, 148],
        "strips": [
            ("04_shoulder_160_f82_90", list(range(82, 91))),
            ("04_anjali_step_f122_130", list(range(122, 131))),
        ],
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def make_strip_image(frames_data: list[tuple[int, float, np.ndarray]], title: str, out_path: Path) -> None:
    if not frames_data:
        return
    tile_w, tile_h = 260, 260
    cols = min(5, len(frames_data))
    rows = (len(frames_data) + cols - 1) // cols
    pad_top = 34
    canvas = Image.new("RGB", (cols * tile_w, pad_top + rows * tile_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title, fill=(240, 240, 240))
    for idx, (f_idx, src_t, bgr) in enumerate(frames_data):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        im.thumbnail((tile_w - 8, tile_h - 26), Image.Resampling.LANCZOS)
        r = idx // cols
        c = idx % cols
        x0 = c * tile_w + (tile_w - im.width) // 2
        y0 = pad_top + r * tile_h + 22
        canvas.paste(im, (x0, y0))
        draw.text((c * tile_w + 6, pad_top + r * tile_h + 4), f"f{f_idx:03d} ({src_t:.2f}s)", fill=(255, 220, 140))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    P3C2_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_SRC_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify prior Phase 3C.1 protected baseline hashes + compute full Phase 3C.2 lock
    p3c1_lock = json.loads((P3C1_DIR / "phase3c1_protected_baseline.json").read_text(encoding="utf-8"))
    prior_check: list[dict[str, Any]] = []
    for rel_key, meta in p3c1_lock.items():
        p = ROOT / rel_key
        if not p.exists():
            raise FileNotFoundError(f"Missing prior protected baseline: {p}")
        cur_sha = sha256_file(p)
        status = "MATCH" if cur_sha == meta["sha256"] else "MISMATCH"
        prior_check.append({"file": rel_key, "status": status, "sha256": cur_sha, "bytes": p.stat().st_size})
        if status != "MATCH":
            raise RuntimeError(f"Protected baseline hash mismatch for {rel_key}: {cur_sha} != {meta['sha256']}")

    protected_hashes: dict[str, dict[str, Any]] = {}
    for rel in IMMUTABLE_BASELINE_FILES:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Expected baseline missing: {p}")
        protected_hashes[rel] = {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}

    # 2. Recovery checkpoint copies under data/blender/experimental/phase3c2/recovery_checkpoint/
    ckpt_copies = [
        P3C1_DIR / "phase3c1_dancer.blend",
        P3C1_DIR / "phase3c1_dancer_test.glb",
        P3C1_DIR / "phase3c1_retarget_01_nattadavu_araimandi.blend",
        P3C1_DIR / "phase3c1_retarget_02_kudithu_mettu.blend",
        P3C1_DIR / "phase3c1_retarget_03_thaiyathaihi_combined.blend",
        P3C1_DIR / "phase3c1_retarget_04_srija_jathi_sequence.blend",
    ]
    ckpt_records: list[dict[str, Any]] = []
    for src in ckpt_copies:
        dst = CHECKPOINT_DIR / src.name.replace("phase3c1_", "phase3c2_ckpt_")
        shutil.copy2(src, dst)
        ckpt_records.append({"src": str(src.relative_to(ROOT)), "dst": str(dst.relative_to(ROOT)), "sha256": sha256_file(dst)})

    # 3. Extract timestamp-matched source video frames
    video_audit: list[dict[str, Any]] = []
    for clip in SOURCE_CLIPS:
        mocap = json.loads(clip["mocap_json"].read_text(encoding="utf-8"))
        start_s = float(mocap["start_s_in_source"])
        frames_meta = {int(fr["frame_index"]): fr for fr in mocap["frames"]}
        vpath = Path(clip["video_path"])
        if not vpath.exists():
            raise FileNotFoundError(f"Source video missing: {vpath}")
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {vpath}")
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        src_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        needed_indices = sorted(set(clip["key_frames"]) | {fi for _, rng in clip["strips"] for fi in rng})
        extracted: dict[int, tuple[float, np.ndarray]] = {}
        for fi in needed_indices:
            t_local = float(frames_meta[fi]["t"])
            t_abs = start_s + t_local
            src_frame_idx = int(round(t_abs * src_fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(src_count - 1, src_frame_idx)))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            extracted[fi] = (t_abs, frame)
            if fi in clip["key_frames"]:
                out_single = TMP_SRC_DIR / f"{clip['clip_id']}_f{fi:03d}_src.png"
                cv2.imwrite(str(out_single), frame)
        cap.release()

        strip_paths: list[str] = []
        for strip_name, rng in clip["strips"]:
            items = [(fi, extracted[fi][0], extracted[fi][1]) for fi in rng if fi in extracted]
            sp = TMP_SRC_DIR / f"{strip_name}.png"
            make_strip_image(items, f"{clip['clip_id']} | src={vpath.name} ({src_fps:.2f}fps) | {strip_name}", sp)
            strip_paths.append(str(sp.relative_to(ROOT)))

        video_audit.append({
            "clip_id": clip["clip_id"],
            "video_path": str(vpath),
            "source_fps": src_fps,
            "source_frame_count": src_count,
            "source_resolution": [src_w, src_h],
            "start_s_in_source": start_s,
            "extracted_key_frames": len(extracted),
            "strips": strip_paths,
        })

    # 4. System telemetry: git status, disk space, blender processes
    git_res = subprocess.run(["git", "status", "--short"], cwd=str(ROOT), capture_output=True, text=True, check=True)
    git_lines = [ln for ln in git_res.stdout.splitlines() if ln.strip()]
    c_free = round(shutil.disk_usage("C:\\").free / (1024**3), 2)
    d_free = round(shutil.disk_usage("D:\\").free / (1024**3), 2)
    proc_res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Get-Process blender -ErrorAction SilentlyContinue | Select-Object Id | ConvertTo-Json"],
        capture_output=True,
        text=True,
    )
    blender_pids_raw = proc_res.stdout.strip()

    out = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "prior_14_baseline_verification": prior_check,
        "protected_baselines": protected_hashes,
        "recovery_checkpoints": ckpt_records,
        "source_video_extraction": video_audit,
        "git_status_short": git_lines,
        "disk_free_gb": {"C": c_free, "D": d_free},
        "running_blender_check": blender_pids_raw or "[]",
    }
    lock_path = P3C2_DIR / "phase3c2_protected_baselines.json"
    lock_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {lock_path} ({len(protected_hashes)} locked baselines, {len(ckpt_records)} checkpoint copies)")
    print(f"Disk free GB: C={c_free}, D={d_free}; git lines={len(git_lines)}; running blender={blender_pids_raw or 'none'}")


if __name__ == "__main__":
    main()
