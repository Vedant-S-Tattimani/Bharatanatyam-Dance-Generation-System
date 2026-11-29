"""Expand Nritya dataset & catalogue with Srija Ramakrishna reference Jathi and remaining full-body adavu clips.

Steps performed:
1. Analyze audio + extract full-body, hand mudra, and FaceLandmarker expressions for
   Srija Ramakrishna's Arangetram reference Jathi (`SrijaJathi1`).
2. Extract remaining qualifying full-body + hand-ready confirmed adavu clips from
   `docs/inventory_report.json` across all missing adavu families.
3. Backfill `face_expr` (MediaPipe FaceLandmarker blendshapes & eye gaze) onto any
   already-extracted `data/motion/*.json` clips so every phrase carries real expressions.
4. Rebuild `data/catalogue/catalogue.json`, merge `SrijaJathi1` units cleanly without
   mutating tracked `docs/inventory_report.json`, and refresh `mudra_annotations.json`.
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

from app.audio.analyzer import analyze_audio  # noqa: E402
from app.catalogue.builder import (  # noqa: E402
    UNCONFIRMED_CATEGORIES,
    _is_unconfirmed_alias_clip,
    _process_clip_for_catalogue,
    build_catalogue,
)
from app.motion.extractor import (  # noqa: E402
    DEFAULT_FACE_MODEL,
    DEFAULT_HAND_MODEL,
    DEFAULT_POSE_MODEL,
    FACE_LANDMARK_HEAD_INDICES,
    extract_clip_motion,
    smooth_contiguous_runs,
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


def _motion_extract_worker(task: dict[str, Any]) -> dict[str, Any]:
    _configure_d_drive_env()
    cv2.setNumThreads(1)
    vpath = Path(task["video_path"])
    mpath = Path(task["motion_path"])
    apath = Path(task["audio_path"])
    beat_times = []
    if apath.is_file():
        beat_times = json.loads(apath.read_text(encoding="utf-8")).get("beat_times_s", [])
    motion = extract_clip_motion(
        video_path=vpath,
        beat_times_s=beat_times,
        pose_model=DEFAULT_POSE_MODEL,
        hand_model=DEFAULT_HAND_MODEL,
        face_model=DEFAULT_FACE_MODEL,
        max_seconds=float(task.get("max_seconds", 0.0)),
    )
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(motion), encoding="utf-8")
    return {
        "stem": task["stem"],
        "n_frames": motion["n_frames"],
        "pose_ratio": motion["final_pose_valid_ratio"],
        "lh_ratio": motion["left_hand_detected_ratio"],
        "rh_ratio": motion["right_hand_detected_ratio"],
        "face_ratio": motion.get("face_detected_ratio", 0.0),
    }


def _face_backfill_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Add `face_expr` to existing extracted motion JSON without altering pose/hand data."""
    _configure_d_drive_env()
    cv2.setNumThreads(1)
    mpath = Path(task["motion_path"])
    vpath = Path(task["video_path"])
    if not mpath.is_file() or not vpath.is_file():
        return {"stem": task["stem"], "status": "missing"}

    motion = json.loads(mpath.read_text(encoding="utf-8"))
    frames = motion.get("frames", [])
    if not frames or "face_expr" in frames[0]:
        return {"stem": task["stem"], "status": "already_has_face"}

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
        min_face_detection_confidence=0.35,
        min_face_presence_confidence=0.35,
    )

    face_seq = np.full((n_frames, 7), np.nan, dtype=float)
    face_mask = np.zeros(n_frames, dtype=bool)
    with mp_vision.FaceLandmarker.create_from_options(face_opts) as face_lm:
        for idx in range(n_frames):
            ok, bgr = cap.read()
            if not ok:
                break
            fr = frames[idx]
            p_img = fr.get("pose_img")
            if not p_img or len(p_img) <= 12:
                continue
            pts = np.asarray(p_img, dtype=float)
            sh_px = 0.5 * (pts[11] + pts[12]) * np.array([width, height])
            hp_px = 0.5 * (pts[23] + pts[24]) * np.array([width, height])
            torso_px = max(float(np.linalg.norm(hp_px - sh_px)), 40.0)
            head_pts = pts[list(FACE_LANDMARK_HEAD_INDICES)]
            head_pts = head_pts[np.all((head_pts >= 0.0) & (head_pts <= 1.0), axis=1)]
            if len(head_pts) == 0:
                continue
            head_xy = np.mean(head_pts, axis=0)
            fx_c = int(head_xy[0] * width)
            fy_c = int(head_xy[1] * height - 0.06 * torso_px)
            f_sz = int(max(120, torso_px * 0.85))
            fx0, fy0 = max(0, fx_c - f_sz // 2), max(0, fy_c - f_sz // 2)
            fx1, fy1 = min(width, fx_c + f_sz // 2), min(height, fy_c + f_sz // 2)
            if fx1 - fx0 < 48 or fy1 - fy0 < 48:
                continue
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
                face_mask[idx] = True
    cap.release()

    face_smooth = smooth_contiguous_runs(face_seq, face_mask, window=smooth_win, polyorder=2)
    for idx, fr in enumerate(frames):
        fr["face_expr"] = np.round(face_smooth[idx], 4).tolist() if face_mask[idx] else None
    motion["face_detected_ratio"] = round(float(np.mean(face_mask)), 4)
    mpath.write_text(json.dumps(motion), encoding="utf-8")
    return {"stem": task["stem"], "status": "backfilled", "face_ratio": motion["face_detected_ratio"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-video", type=Path, default=DEFAULT_REF_VIDEO)
    parser.add_argument("--max-seconds", type=float, default=45.0, help="Clip cap for remaining dataset clips (0=full).")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-backfill", action="store_true")
    args = parser.parse_args()

    _configure_d_drive_env()

    audio_dir = ROOT / "data" / "audio"
    motion_dir = ROOT / "data" / "motion"
    inv = json.loads((ROOT / "docs" / "inventory_report.json").read_text(encoding="utf-8"))

    # 1. Reference Srija Ramakrishna Jathi
    ref_stem = "SrijaJathi1"
    ref_video = args.ref_video
    ref_audio_json = audio_dir / f"{ref_stem}_analysis.json"
    ref_motion_json = motion_dir / f"{ref_stem}.json"
    if ref_video.is_file():
        if not ref_audio_json.is_file():
            print(f"[1/5] Analyzing reference audio: {ref_video.name}")
            analysis, _, _ = analyze_audio(ref_video, tala_name="adi", use_demucs=True)
            ref_audio_json.parent.mkdir(parents=True, exist_ok=True)
            ref_audio_json.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
        if not ref_motion_json.is_file():
            print(f"[1/5] Extracting reference full motion + hands + face: {ref_video.name}")
            res = _motion_extract_worker({
                "stem": ref_stem,
                "video_path": str(ref_video),
                "motion_path": str(ref_motion_json),
                "audio_path": str(ref_audio_json),
                "max_seconds": 0.0,
            })
            print(f"      -> SrijaJathi1: {res}")

    # 2. Qualifying confirmed clips not yet extracted
    qualifying = [
        c for c in inv["clips"]
        if not c.get("broken")
        and not _is_unconfirmed_alias_clip(c)
        and c.get("adavu_canonical") not in UNCONFIRMED_CATEGORIES
        and c["visibility"]["full_body_visible"]
        and c["visibility"]["hands_mudra_ready"]
    ]
    missing = [c for c in qualifying if not (motion_dir / f"{Path(c['filename']).stem}.json").is_file()]
    print(f"[2/5] Qualifying confirmed clips: {len(qualifying)} | Missing motion: {len(missing)}")

    # Audio analysis sequentially (GPU Demucs) for any missing audio JSONs
    for c in missing:
        stem = Path(c["filename"]).stem
        apath = audio_dir / f"{stem}_analysis.json"
        if not apath.is_file():
            vpath = ROOT / "data" / "adavus" / c["relative_path"]
            analysis, _, _ = analyze_audio(vpath, tala_name="adi", use_demucs=True)
            apath.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
            src = analysis.get("percussion_source") or analysis.get("sep_backend") or "audio"
            print(f"      audio {stem}: {analysis.get('bpm_median', 0):.2f} BPM ({src})")

    # Motion extraction in parallel for missing clips
    if missing:
        tasks = [
            {
                "stem": Path(c["filename"]).stem,
                "video_path": str(ROOT / "data" / "adavus" / c["relative_path"]),
                "motion_path": str(motion_dir / f"{Path(c['filename']).stem}.json"),
                "audio_path": str(audio_dir / f"{Path(c['filename']).stem}_analysis.json"),
                "max_seconds": args.max_seconds,
            }
            for c in missing
        ]
        print(f"[2/5] Extracting motion+hands+face for {len(tasks)} clips ({args.workers} workers, max_seconds={args.max_seconds})...")
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(_motion_extract_worker, tasks):
                print(f"      motion {r['stem']}: frames={r['n_frames']} pose={r['pose_ratio']:.2f} lh={r['lh_ratio']:.2f} rh={r['rh_ratio']:.2f} face={r['face_ratio']:.2f}")

    # 3. Backfill face_expr on already-extracted qualifying clips
    if not args.skip_backfill and DEFAULT_FACE_MODEL.is_file():
        bf_tasks = [
            {
                "stem": Path(c["filename"]).stem,
                "video_path": str(ROOT / "data" / "adavus" / c["relative_path"]),
                "motion_path": str(motion_dir / f"{Path(c['filename']).stem}.json"),
            }
            for c in qualifying
        ]
        print(f"[3/5] Checking/backfilling face expressions across {len(bf_tasks)} clips...")
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(_face_backfill_worker, bf_tasks):
                if r["status"] == "backfilled":
                    print(f"      face {r['stem']}: ratio={r['face_ratio']:.2f}")

    # 4. Rebuild catalogue and merge SrijaJathi1 reference clip units
    print("[4/5] Rebuilding data/catalogue/catalogue.json...")
    catalogue = build_catalogue(ROOT)
    if ref_motion_json.is_file() and ref_audio_json.is_file():
        ref_res = _process_clip_for_catalogue({
            "root": str(ROOT),
            "clip": {"filename": f"{ref_stem}.mp4", "adavu_canonical": "TheerumanamAdavu", "adavu_alternates": []},
            "min_segment_s": catalogue["quality_rules"]["min_segment_s"],
            "min_hand_ratio": 0.45,
            "max_scale_cv": 0.25,
            "target_phrase_beats": catalogue["quality_rules"]["target_phrase_beats"],
        })
        if ref_res["status"] == "included" and ref_res["units"]:
            catalogue["units"].extend(ref_res["units"])
            bucket = catalogue["per_adavu_summary"].setdefault(
                "TheerumanamAdavu",
                {"confirmed": True, "clips_evaluated": 0, "clips_included": 0, "clean_segments": 0, "phrase_units": 0, "clean_dur_s": 0.0},
            )
            bucket["clips_evaluated"] += 1
            bucket["clips_included"] += 1
            bucket["clean_segments"] += ref_res["clean_segments"]
            bucket["phrase_units"] += len(ref_res["units"])
            bucket["clean_dur_s"] = round(bucket["clean_dur_s"] + ref_res["clean_dur_s"], 2)
            catalogue["adavu_categories"] = sorted(catalogue["per_adavu_summary"].keys())
            catalogue["confirmed_adavu_categories"] = sorted(
                k for k in catalogue["per_adavu_summary"] if k not in UNCONFIRMED_CATEGORIES
            )
            catalogue["total_units"] = len(catalogue["units"])
            catalogue["confirmed_units"] = sum(1 for u in catalogue["units"] if u["confirmed"])
            catalogue["unconfirmed_units"] = sum(1 for u in catalogue["units"] if not u["confirmed"])
            cat_out = ROOT / "data" / "catalogue" / "catalogue.json"
            cat_out.write_text(json.dumps(catalogue, indent=2), encoding="utf-8")
            print(f"      -> Merged {len(ref_res['units'])} SrijaJathi1 units into TheerumanamAdavu")
        else:
            print(f"      -> Warning: SrijaJathi1 excluded ({ref_res['status']})")

    # 5. Refresh mudra annotations
    clf = MudraClassifier(ROOT / "models" / "mudra_landmark_classifier.joblib", ROOT / "models" / "mudra_landmark_classifier.json")
    if clf.available:
        anns = annotate_catalogue(ROOT, catalogue, clf, out_path=ROOT / "data" / "catalogue" / "mudra_annotations.json")
        print(f"[5/5] Annotated {len(anns)} units with MudraClassifier")

    print(
        f"DONE: total_units={catalogue['total_units']}, confirmed_units={catalogue['confirmed_units']}, "
        f"confirmed_categories={len(catalogue['confirmed_adavu_categories'])} -> {catalogue['confirmed_adavu_categories']}"
    )


if __name__ == "__main__":
    main()
