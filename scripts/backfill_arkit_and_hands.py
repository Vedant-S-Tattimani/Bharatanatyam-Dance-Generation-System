"""Backfill full 52-channel ARKit blendshapes (face_arkit) & recover missed blurred hands from real video frames.

Never invents synthetic poses: only reads real pixels from each source video using
MediaPipe FaceLandmarker (52 channels) and second-pass wider wrist-crop HandLandmarker
on frames where a genuine wrist landmark is visible in frame. Null stays None whenever
a detector finds no hand or face.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.catalogue.builder import build_catalogue  # noqa: E402
from app.motion.extractor import (  # noqa: E402
    ARKIT_BLENDSHAPE_NAMES,
    DEFAULT_FACE_MODEL,
    DEFAULT_HAND_MODEL,
    FACE_LANDMARK_HEAD_INDICES,
    L_HP,
    L_IX,
    L_SH,
    L_WR,
    R_HP,
    R_IX,
    R_SH,
    R_WR,
    smooth_contiguous_runs,
    verify_and_assign_hand,
)
from app.motion.mudra import MudraClassifier, annotate_catalogue  # noqa: E402

DEFAULT_REF_VIDEO = Path(
    r"d:\downloads\Fast paced BHARATANATYAM JATHI_ Angayaar kanni Varnam_ jathis_ Srija Ramakrishna_ Arangetram_720p.mp4"
)


def _configure_d_drive_env() -> None:
    tmp_dir = ROOT / "data" / "tmp"
    cache_dir = ROOT / "data" / "cache"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TEMP", str(tmp_dir))
    os.environ.setdefault("TMP", str(tmp_dir))
    os.environ.setdefault("TORCH_HOME", str(cache_dir / "torch"))


def _compute_hand_rel(
    h_img: np.ndarray,
    torso_px: float,
    width: int,
    height: int,
) -> np.ndarray:
    pts_px = h_img[:, :2] * np.array([width, height], dtype=float)
    pts_rel = (pts_px - pts_px[0]) / max(torso_px, 1e-3)
    z_rel = (h_img[:, 2] - h_img[0, 2]) * (width / max(torso_px, 1e-3))
    return np.column_stack([pts_rel, z_rel])


def _backfill_worker(task: dict[str, Any]) -> dict[str, Any]:
    _configure_d_drive_env()
    cv2.setNumThreads(1)
    mpath = Path(task["motion_path"])
    vpath = Path(task["video_path"])
    force = bool(task.get("force", False))
    if not mpath.is_file() or not vpath.is_file():
        return {"stem": task["stem"], "status": "missing"}

    motion = json.loads(mpath.read_text(encoding="utf-8"))
    frames = motion.get("frames", [])
    if not frames:
        return {"stem": task["stem"], "status": "empty"}

    already_has_arkit = any(fr.get("face_arkit") is not None for fr in frames)
    if already_has_arkit and not force:
        return {"stem": task["stem"], "status": "already_has_arkit"}

    n_frames = len(frames)
    fps = float(motion.get("fps", 30.0))
    width = int(motion.get("width", 1280))
    height = int(motion.get("height", 720))
    smooth_win = 7 if fps >= 45.0 else 5

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        return {"stem": task["stem"], "status": "video_open_error"}

    face_opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_FACE_MODEL)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        min_face_detection_confidence=0.32,
        min_face_presence_confidence=0.32,
    )
    hand_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_HAND_MODEL)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.25,
    )

    face_seq = np.full((n_frames, 7), np.nan, dtype=float)
    arkit_seq = np.full((n_frames, len(ARKIT_BLENDSHAPE_NAMES)), np.nan, dtype=float)
    face_mask = np.zeros(n_frames, dtype=bool)

    lh_seq = np.full((n_frames, 21, 3), np.nan, dtype=float)
    rh_seq = np.full((n_frames, 21, 3), np.nan, dtype=float)
    lh_mask = np.zeros(n_frames, dtype=bool)
    rh_mask = np.zeros(n_frames, dtype=bool)
    lh_new = np.zeros(n_frames, dtype=bool)
    rh_new = np.zeros(n_frames, dtype=bool)

    torso_samples = []
    for idx, fr in enumerate(frames):
        p_img = fr.get("pose_img")
        if p_img and len(p_img) >= 25:
            pts = np.asarray(p_img, dtype=float)
            sh_px = 0.5 * (pts[L_SH, :2] + pts[R_SH, :2]) * np.array([width, height])
            hp_px = 0.5 * (pts[L_HP, :2] + pts[R_HP, :2]) * np.array([width, height])
            torso_samples.append(max(float(np.linalg.norm(hp_px - sh_px)), 40.0))
        if fr.get("left_hand_img") is not None:
            arr_l = np.asarray(fr["left_hand_img"], dtype=float)
            lh_seq[idx, :, :arr_l.shape[1]] = arr_l[:, :3]
            if arr_l.shape[1] == 2:
                lh_seq[idx, :, 2] = 0.0
            lh_mask[idx] = True
        if fr.get("right_hand_img") is not None:
            arr_r = np.asarray(fr["right_hand_img"], dtype=float)
            rh_seq[idx, :, :arr_r.shape[1]] = arr_r[:, :3]
            if arr_r.shape[1] == 2:
                rh_seq[idx, :, 2] = 0.0
            rh_mask[idx] = True
    torso_img_px = float(np.median(torso_samples)) if torso_samples else 120.0

    recovered_hands = {"left": 0, "right": 0}
    with mp_vision.FaceLandmarker.create_from_options(face_opts) as face_lm, \
         mp_vision.HandLandmarker.create_from_options(hand_opts) as hand_lm:
        for idx in range(n_frames):
            ok, bgr = cap.read()
            if not ok:
                break
            fr = frames[idx]
            p_img = fr.get("pose_img")
            if not p_img or len(p_img) < 25:
                continue

            pts = np.asarray(p_img, dtype=float)
            img_arr = np.column_stack([pts[:, :3], np.ones((len(pts), 1), dtype=float)])
            sh_px = 0.5 * (pts[L_SH, :2] + pts[R_SH, :2]) * np.array([width, height])
            hp_px = 0.5 * (pts[L_HP, :2] + pts[R_HP, :2]) * np.array([width, height])
            torso_px = max(float(np.linalg.norm(hp_px - sh_px)), 40.0)
            rgb = None

            # 1. FaceLandmarker 52 ARKit extraction on detected head center
            head_pts = pts[list(FACE_LANDMARK_HEAD_INDICES), :2]
            in_bounds = np.all((head_pts >= 0.01) & (head_pts <= 0.99), axis=1)
            head_pts = head_pts[in_bounds]
            if len(head_pts) > 0:
                head_xy = np.mean(head_pts, axis=0)
                fx_c = int(head_xy[0] * width)
                fy_c = int(head_xy[1] * height - 0.06 * torso_px)
                f_sz = int(max(120, torso_px * 0.85))
                fx0, fy0 = max(0, fx_c - f_sz // 2), max(0, fy_c - f_sz // 2)
                fx1, fy1 = min(width, fx_c + f_sz // 2), min(height, fy_c + f_sz // 2)
                if fx1 - fx0 >= 48 and fy1 - fy0 >= 48:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    fcrop = np.ascontiguousarray(rgb[fy0:fy1, fx0:fx1])
                    fcrop_rs = cv2.resize(fcrop, (256, 256), interpolation=cv2.INTER_LINEAR)
                    fres = face_lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=fcrop_rs))
                    if fres.face_blendshapes:
                        bs = {b.category_name: float(b.score) for b in fres.face_blendshapes[0]}
                        smile = float(np.clip(0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)) * 1.15, 0.0, 1.0))
                        brow_raise = float(np.clip(max(bs.get("browInnerUp", 0.0), 0.5 * (bs.get("browOuterUpLeft", 0.0) + bs.get("browOuterUpRight", 0.0))) * 1.4, 0.0, 1.0))
                        brow_focus = float(np.clip(0.5 * (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0)) * 1.5, 0.0, 1.0))
                        blink = float(np.clip(0.5 * (bs.get("eyeBlinkLeft", 0.0) + bs.get("eyeBlinkRight", 0.0)) * 1.2, 0.0, 1.0))
                        mouth_open = float(np.clip(bs.get("jawOpen", 0.0) * 1.4, 0.0, 1.0))
                        gaze_x = float(np.clip(0.5 * ((bs.get("eyeLookOutLeft", 0.0) + bs.get("eyeLookInRight", 0.0)) - (bs.get("eyeLookOutRight", 0.0) + bs.get("eyeLookInLeft", 0.0))) * 1.1, -1.0, 1.0))
                        gaze_y = float(np.clip(0.5 * ((bs.get("eyeLookUpLeft", 0.0) + bs.get("eyeLookUpRight", 0.0)) - (bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0))) * 1.1, -1.0, 1.0))
                        face_seq[idx] = [smile, brow_raise, brow_focus, blink, mouth_open, gaze_x, gaze_y]
                        arkit_seq[idx] = [float(np.clip(bs.get(name, 0.0), 0.0, 1.0)) for name in ARKIT_BLENDSHAPE_NAMES]
                        face_mask[idx] = True

            # 2. Second-pass genuine hand detection recovery on dropped frames where wrist is in frame
            crop_sz = int(max(168, torso_px * 0.85))
            for side, wi, ii, h_seq, h_mask, h_new in (
                ("left", L_WR, L_IX, lh_seq, lh_mask, lh_new),
                ("right", R_WR, R_IX, rh_seq, rh_mask, rh_new),
            ):
                if h_mask[idx]:
                    continue
                wx, wy = float(pts[wi, 0]), float(pts[wi, 1])
                if not (0.04 <= wx <= 0.96 and 0.04 <= wy <= 0.96):
                    continue
                cx = int(((pts[wi, 0] + pts[ii, 0]) * 0.5) * width)
                cy = int(((pts[wi, 1] + pts[ii, 1]) * 0.5) * height)
                x0, y0 = max(0, cx - crop_sz // 2), max(0, cy - crop_sz // 2)
                x1, y1 = min(width, cx + crop_sz // 2), min(height, cy + crop_sz // 2)
                if x1 - x0 < 48 or y1 - y0 < 48:
                    continue
                if rgb is None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                hcrop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
                # Upscale fast-motion hand crops cleanly when small
                if max(hcrop.shape[:2]) < 224:
                    hcrop_det = cv2.resize(hcrop, (224, 224), interpolation=cv2.INTER_CUBIC)
                else:
                    hcrop_det = hcrop
                hres = hand_lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=hcrop_det))
                if hres.hand_landmarks:
                    hl = hres.hand_landmarks[0]
                    h_full = np.array(
                        [[(pt.x * (x1 - x0) + x0) / width, (pt.y * (y1 - y0) + y0) / height, pt.z] for pt in hl],
                        dtype=float,
                    )
                    ok_side, _ = verify_and_assign_hand(h_full, side, img_arr, torso_px, width, height)
                    if ok_side:
                        h_seq[idx] = h_full
                        h_mask[idx] = True
                        h_new[idx] = True
                        recovered_hands[side] += 1

    cap.release()

    face_smooth = smooth_contiguous_runs(face_seq, face_mask, window=smooth_win, polyorder=2)
    arkit_smooth = smooth_contiguous_runs(arkit_seq, face_mask, window=smooth_win, polyorder=2)
    lh_smooth = smooth_contiguous_runs(lh_seq, lh_mask, window=smooth_win, polyorder=2)
    rh_smooth = smooth_contiguous_runs(rh_seq, rh_mask, window=smooth_win, polyorder=2)

    for idx, fr in enumerate(frames):
        fr["face_expr"] = np.round(face_smooth[idx], 4).tolist() if face_mask[idx] else None
        fr["face_arkit"] = np.round(np.clip(arkit_smooth[idx], 0.0, 1.0), 3).tolist() if face_mask[idx] else None
        if lh_new[idx]:
            fr["left_hand_img"] = np.round(lh_smooth[idx, :, :2], 4).tolist()
            fr["left_hand_rel"] = np.round(_compute_hand_rel(lh_smooth[idx], torso_img_px, width, height), 4).tolist()
        if rh_new[idx]:
            fr["right_hand_img"] = np.round(rh_smooth[idx, :, :2], 4).tolist()
            fr["right_hand_rel"] = np.round(_compute_hand_rel(rh_smooth[idx], torso_img_px, width, height), 4).tolist()

    motion["face_detected_ratio"] = round(float(np.mean(face_mask)), 4)
    motion["left_hand_detected_ratio"] = round(float(np.mean(lh_mask)), 4)
    motion["right_hand_detected_ratio"] = round(float(np.mean(rh_mask)), 4)
    mpath.write_text(json.dumps(motion), encoding="utf-8")
    return {
        "stem": task["stem"],
        "status": "backfilled",
        "face_ratio": motion["face_detected_ratio"],
        "lh_rec": recovered_hands["left"],
        "rh_rec": recovered_hands["right"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    _configure_d_drive_env()
    cat_path = ROOT / "data" / "catalogue" / "catalogue.json"
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    vid_map: dict[str, Path] = {}
    for ext in ("*.mp4", "*.webm", "*.mkv", "*.mov"):
        for p in (ROOT / "data" / "adavus").rglob(ext):
            vid_map[p.stem] = p
    if DEFAULT_REF_VIDEO.is_file():
        vid_map["SrijaJathi1"] = DEFAULT_REF_VIDEO

    stems_seen: dict[str, str] = {}
    for u in cat.get("units", []):
        stems_seen[str(u["source_stem"])] = str(u["motion_path"])

    tasks = []
    for stem, mrel in sorted(stems_seen.items()):
        vpath = vid_map.get(stem)
        if vpath is None:
            continue
        tasks.append({
            "stem": stem,
            "motion_path": str(ROOT / mrel),
            "video_path": str(vpath),
            "force": args.force,
        })

    print(f"Backfilling face_arkit (52 channels) + 2nd-pass hands across {len(tasks)} stems ({args.workers} workers)...")
    total_lh, total_rh, done = 0, 0, 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_backfill_worker, tasks):
            if res["status"] == "backfilled":
                done += 1
                total_lh += int(res["lh_rec"])
                total_rh += int(res["rh_rec"])
                print(f"  [{done}/{len(tasks)}] {res['stem']}: face={res['face_ratio']:.2f}, +lh={res['lh_rec']}, +rh={res['rh_rec']}")
            else:
                print(f"  {res['stem']}: {res['status']}")

    # Refresh mudra annotations in case 2nd-pass hands unlocked newly annotatable units
    clf = MudraClassifier(ROOT / "models" / "mudra_landmark_classifier.joblib", ROOT / "models" / "mudra_landmark_classifier.json")
    if clf.available:
        anns = annotate_catalogue(ROOT, cat, clf, out_path=ROOT / "data" / "catalogue" / "mudra_annotations.json")
        print(f"Refreshed mudra annotations across {len(anns)} units.")
    print(f"DONE: updated={done} stems, recovered_hands: +L={total_lh}, +R={total_rh}")


if __name__ == "__main__":
    main()
