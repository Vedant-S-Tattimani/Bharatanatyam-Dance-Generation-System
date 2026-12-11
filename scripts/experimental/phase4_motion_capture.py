"""Phase 4 Step 1 & 2: Audit Bharatanatyam Motion Recordings & Extract Intermediate Mocap.

Runs strictly inside project `.venv` (Python 3.12). Does NOT import `bpy` or modify
any production file (`backend/`, `frontend/`, `data/motion/`).

Outputs (all under D:\\dance clone\\data\\blender\\experimental\\):
  - `phase4_motion_inventory.json`: Complete audit of existing 162 source videos and
    78 extracted motion files (FPS, durations, landmarks, coordinate system, normalization,
    root/contact availability, category coverage, caveats).
  - `mocap/<clip_id>.json`: Clean documented intermediate mocap representation for
    selected Bharatanatyam sequences (separated root translation, body landmarks in
    Blender Z-up meters, finger joint hinge angles where hands are detected,
    hysteretic stance/foot-contact candidates, and explicit monocular depth uncertainty).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
MOCAP_DIR = EXP_DIR / "mocap"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"
INVENTORY_OUT = EXP_DIR / "phase4_motion_inventory.json"

# Match Phase 2 rigged character anatomical torso scale (spine pelvis->chest ~0.46 m)
TORSO_TO_METERS = 0.46

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}

# Default curated 5-second real Bharatanatyam test clips verified active & valid
DEFAULT_CLIPS: list[dict[str, Any]] = [
    {
        "clip_id": "01_nattadavu_araimandi",
        "source_stem": "Nattadavu1",
        "category": "Araimandi transition + Nattadavu adavu + Arm/Mudra transitions",
        "start_s": 16.0,
        "end_s": 21.0,
    },
    {
        "clip_id": "02_kudithu_mettu",
        "source_stem": "KudithuMettuAdavu1",
        "category": "Kudithu Mettu heel-raise & landing",
        "start_s": 35.0,
        "end_s": 40.0,
    },
    {
        "clip_id": "03_thaiyathaihi_combined",
        "source_stem": "ThaiyaThaihi4",
        "category": "Combined upper + lower body adavu sequence with strikes & mudras",
        "start_s": 53.0,
        "end_s": 58.0,
    },
    {
        "clip_id": "04_srija_jathi_sequence",
        "source_stem": "SrijaJathi1",
        "category": "Fast multi-step Bharatanatyam Jathi stage travel & footwork",
        "start_s": 5.0,
        "end_s": 10.0,
    },
]

# MediaPipe Hand 21-point joint triplets for anatomical finger bend extraction (prox, mid, tip)
FINGER_CHAINS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("thumb", (0, 1, 2, 3, 4)),
    ("f_index", (0, 5, 6, 7, 8)),
    ("f_middle", (0, 9, 10, 11, 12)),
    ("f_ring", (0, 13, 14, 15, 16)),
    ("f_pinky", (0, 17, 18, 19, 20)),
)


def _ensure_d_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    MOCAP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _classify_adavu_capabilities(stem: str, entry: dict[str, Any]) -> list[str]:
    low = stem.lower()
    tags: list[str] = []
    if "nattadavu" in low or "mandi" in low:
        tags.append("araimandi_transitions")
    if "thattadavu" in low or "nattadavu" in low or "sarukkal" in low or "paraval" in low:
        tags.append("basic_adavu")
    if "kudithu" in low or "mettu" in low or "thattimettu" in low:
        tags.append("kudithu_mettu_heel_raise")
    if entry.get("left_hand_detected_ratio", 0.0) >= 0.75 and entry.get("right_hand_detected_ratio", 0.0) >= 0.75:
        tags.append("clean_arm_and_mudra_transitions")
    if any(k in low for k in ("thaiya", "jathi", "korvai", "theerumanam", "thahatha")):
        tags.append("combined_upper_lower_sequence")
    return tags


def audit_motion_inventory(read_video_headers: bool = True) -> dict[str, Any]:
    """Step 1: Inspect existing video recordings, motion JSONs, and extractor pipeline."""
    video_files = sorted(
        p for p in (ROOT / "data" / "adavus").rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    motion_files = sorted((ROOT / "data" / "motion").glob("*.json"))
    motion_by_stem = {p.stem: p for p in motion_files}

    formats: dict[str, int] = {}
    fps_hist: dict[str, int] = {}
    video_records: list[dict[str, Any]] = []

    for vp in video_files:
        ext = vp.suffix.lower()
        formats[ext] = formats.get(ext, 0) + 1
        rec: dict[str, Any] = {
            "filename": vp.name,
            "stem": vp.stem,
            "relative_path": str(vp.relative_to(ROOT)).replace("\\", "/"),
            "size_bytes": vp.stat().st_size,
            "has_extracted_motion": vp.stem in motion_by_stem,
        }
        if read_video_headers:
            cap = cv2.VideoCapture(str(vp))
            if cap.isOpened():
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                fcnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                dur = round(fcnt / fps, 3) if fps > 0 else 0.0
                rec.update({"fps": round(fps, 3), "frame_count": fcnt, "width": w, "height": h, "duration_s": dur})
                key_fps = f"{round(fps, 2)}"
                fps_hist[key_fps] = fps_hist.get(key_fps, 0) + 1
            cap.release()
        video_records.append(rec)

    motion_records: list[dict[str, Any]] = []
    clips_with_hands = 0
    clips_with_face = 0
    clips_with_arkit = 0
    total_dur_s = 0.0
    for mp_path in motion_files:
        d = json.loads(mp_path.read_text(encoding="utf-8"))
        frames = d.get("frames", [])
        sample_fr = next((f for f in frames if f.get("valid")), {})
        has_arkit = any(f.get("face_arkit") is not None for f in frames[:200])
        has_face = float(d.get("face_detected_ratio", 0.0)) > 0.0
        has_hands = (
            float(d.get("left_hand_detected_ratio", 0.0)) > 0.0
            or float(d.get("right_hand_detected_ratio", 0.0)) > 0.0
        )
        if has_hands:
            clips_with_hands += 1
        if has_face:
            clips_with_face += 1
        if has_arkit:
            clips_with_arkit += 1
        dur = float(d.get("duration_s", 0.0))
        total_dur_s += dur

        entry = {
            "stem": mp_path.stem,
            "video": d.get("video"),
            "fps": d.get("fps"),
            "duration_s": dur,
            "n_frames": d.get("n_frames"),
            "pose_valid_ratio": d.get("final_pose_valid_ratio"),
            "left_hand_detected_ratio": d.get("left_hand_detected_ratio"),
            "right_hand_detected_ratio": d.get("right_hand_detected_ratio"),
            "face_detected_ratio": d.get("face_detected_ratio"),
            "has_face_arkit": has_arkit,
            "foot_strike_count": len(d.get("foot_strikes", [])),
            "torso_scale_cv": d.get("depth_travel_reliability", {}).get("torso_scale_cv"),
            "flagged_long_gap_count": len(d.get("flagged_long_gaps", [])),
            "sample_keys": list(sample_fr.keys()),
        }
        entry["movement_capabilities"] = _classify_adavu_capabilities(mp_path.stem, entry)
        motion_records.append(entry)

    inventory = {
        "schema_version": "1.0",
        "source_extractor": "backend/app/motion/extractor.py",
        "summary": {
            "total_source_videos": len(video_files),
            "video_formats": formats,
            "video_fps_histogram": fps_hist,
            "total_extracted_motion_files": len(motion_files),
            "total_extracted_duration_min": round(total_dur_s / 60.0, 2),
            "clips_with_hands_landmarks": clips_with_hands,
            "clips_with_face_landmarks": clips_with_face,
            "clips_with_52_arkit_channels": clips_with_arkit,
        },
        "normalization_and_conventions": {
            "pose_landmarks": "33 MediaPipe Pose landmarks normalized by median shoulders-to-hips torso length (1.0 torso unit ~ 0.46 m)",
            "facing_rotation": "ONE constant opening yaw rotation (rotate_y) per clip from opening valid frames",
            "pose_world_axes": "+X anatomical left, -Y world up (+Y down), -Z camera forward (+Z back); hip-centered",
            "hand_landmarks": "21 landmarks per hand in wrist-relative torso units when detected; None when missing/occluded (never fabricated)",
            "face_signals": "7 compressed face_expr scalars + 52 Apple ARKit FaceLandmarker channels when face crop succeeds; else None",
            "root_and_foot_contact": {
                "travel_x": "2D horizontal hip excursion in torso units relative to opening valid frame",
                "jump_y": "Minimum of rolling-baseline-referenced ankle/heel/foot heights in torso units",
                "foot_l_y_foot_r_y": "Per-foot elevation above 95th-percentile rolling image floor baseline",
                "foot_strikes": "Discrete strike peaks from rolling baseline ankle+heel average",
                "critical_limitations": [
                    "Monocular RGB cannot measure true forward/backward world Z stage travel (`travel_z` absent).",
                    "World pose Z axis shows depth bias and perspective compression during oblique/180-deg turns.",
                    "Hand Z depth derives from image wrist-crop scale; finger bend angles are more reliable than hand-Z offsets.",
                    "2D floor baseline drifts slightly if torso pixel height varies (monitored via `torso_scale_cv`).",
                ],
            },
        },
        "selected_phase4_test_sequences": DEFAULT_CLIPS,
        "extracted_motions": motion_records,
        "source_videos": video_records,
    }
    INVENTORY_OUT.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    return inventory


def _to_blender_coords(p_mp: list[float], scale_m: float = TORSO_TO_METERS) -> list[float]:
    """Exact rigid rotation (det=+1) from MediaPipe `pose_world` to Blender Z-up, -Y forward, +X left meters."""
    px, py, pz = float(p_mp[0]), float(p_mp[1]), float(p_mp[2])
    return [round(px * scale_m, 5), round(pz * scale_m, 5), round(-py * scale_m, 5)]


def _extract_finger_hinges(hand_rel_mp: list[list[float]] | None, scale_m: float = TORSO_TO_METERS) -> dict[str, list[float]] | None:
    """Convert 21 relative hand landmarks into sagittal-plane 3-joint flexion angles (radians)."""
    if not hand_rel_mp or len(hand_rel_mp) < 21:
        return None
    pts_raw = np.asarray(hand_rel_mp, dtype=np.float64)
    # Clamp excessive monocular crop depth noise to maintain planar anatomical hand integrity
    xy_span = float(max(np.ptp(pts_raw[:, 0]), np.ptp(pts_raw[:, 1]), 0.08))
    z_clamped = np.clip(pts_raw[:, 2] - pts_raw[0, 2], -0.45 * xy_span, 0.45 * xy_span)
    pts = np.column_stack([
        (pts_raw[:, 0] - pts_raw[0, 0]) * scale_m,
        z_clamped * scale_m,
        -(pts_raw[:, 1] - pts_raw[0, 1]) * scale_m,
    ])

    palm_fwd = pts[9] - pts[0]
    nf = float(np.linalg.norm(palm_fwd))
    u_fwd = palm_fwd / max(nf, 1e-6)
    palm_lat_raw = pts[5] - pts[17]
    palm_lat = palm_lat_raw - u_fwd * float(np.dot(palm_lat_raw, u_fwd))
    nl = float(np.linalg.norm(palm_lat))
    u_lat = palm_lat / max(nl, 1e-6)

    bends: dict[str, list[float]] = {}
    for fname, chain in FINGER_CHAINS:
        seg_angles: list[float] = []
        for idx in range(1, 4):  # MCP (.01), PIP (.02), DIP (.03)
            # Use palm centerline as MCP proximal reference & strip lateral palmar splay so straight Pataka stays open
            v_prev = palm_fwd if (idx == 1 and fname != "thumb") else (pts[chain[idx]] - pts[chain[idx - 1]])
            v_next = pts[chain[idx + 1]] - pts[chain[idx]]
            if fname != "thumb":
                v_prev = v_prev - u_lat * float(np.dot(v_prev, u_lat))
                v_next = v_next - u_lat * float(np.dot(v_next, u_lat))
            n1 = float(np.linalg.norm(v_prev))
            n2 = float(np.linalg.norm(v_next))
            if n1 < 1e-5 or n2 < 1e-5:
                seg_angles.append(0.0)
                continue
            cos_a = float(np.clip(np.dot(v_prev / n1, v_next / n2), -1.0, 1.0))
            ang = math.acos(cos_a)
            if fname == "thumb" and idx == 1:
                ang = max(0.0, ang - 0.50)  # Subtract natural resting CMC abduction
            max_rad = math.radians(50.0 if fname == "thumb" else 90.0)
            seg_angles.append(round(float(min(ang, max_rad)), 4))
        bends[fname] = seg_angles

    return {
        "bends_rad": bends,
        "palm_fwd_vec": [round(float(x / max(nf, 1e-6)), 5) for x in palm_fwd],
        "palm_lat_vec": [round(float(x / max(nl, 1e-6)), 5) for x in palm_lat_raw],
        "depth_span_clamped_ratio": round(float(np.ptp(z_clamped) / max(xy_span, 1e-4)), 4),
    }


def extract_intermediate_clip(
    source_stem: str,
    clip_id: str,
    start_s: float,
    end_s: float,
    category: str,
) -> Path:
    """Step 2: Emit structured Blender-ready intermediate mocap JSON with separated root, contacts & uncertainty."""
    mpath = ROOT / "data" / "motion" / f"{source_stem}.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Missing source motion file: {mpath}")
    src = json.loads(mpath.read_text(encoding="utf-8"))
    fps = float(src["fps"])
    raw_frames = src["frames"]
    i0 = max(0, int(round(start_s * fps)))
    i1 = min(len(raw_frames), int(round(end_s * fps)))
    sub = raw_frames[i0:i1]
    if not sub:
        raise ValueError(f"Empty window [{start_s}, {end_s}] for {source_stem}")

    # Compute ankle heights and horizontal world speeds for stance hysteretic detection
    times = [round(float(f["t"]) - float(sub[0]["t"]), 4) for f in sub]
    raw_tx0 = float(sub[0].get("travel_x") or 0.0)

    # First pass extract Blender-local foot positions + global world ankle XY to compute velocity
    ankle_world_l: list[np.ndarray] = []
    ankle_world_r: list[np.ndarray] = []
    out_frames: list[dict[str, Any]] = []

    for idx, f in enumerate(sub):
        valid = bool(f.get("valid") and f.get("pose_world"))
        if not valid:
            ankle_world_l.append(np.array([np.nan, np.nan]))
            ankle_world_r.append(np.array([np.nan, np.nan]))
            out_frames.append({
                "frame_index": idx,
                "t": times[idx],
                "valid": False,
                "interpolated": bool(f.get("interpolated", False)),
                "root_translation_m": None,
                "body_points_local_m": None,
                "left_hand": None,
                "right_hand": None,
                "foot_contact": {"left_planted": False, "right_planted": False, "left_height_m": None, "right_height_m": None},
                "confidence": {"pose_valid": 0.0, "left_hand_detected": False, "right_hand_detected": False, "monocular_depth_uncertainty": 1.0},
            })
            continue

        pw = f["pose_world"]
        tx_rel_m = (float(f.get("travel_x") or 0.0) - raw_tx0) * TORSO_TO_METERS
        jump_m = max(0.0, float(f.get("jump_y") or 0.0)) * TORSO_TO_METERS
        fl_m = max(0.0, float(f.get("foot_l_y") or 0.0)) * TORSO_TO_METERS
        fr_m = max(0.0, float(f.get("foot_r_y") or 0.0)) * TORSO_TO_METERS

        # Map all 33 pose landmarks into Blender character-local meters (grounded so lowest stance foot sits near Z = 0)
        bl_pts = [_to_blender_coords(p, TORSO_TO_METERS) for p in pw]
        foot_min_z = min(bl_pts[i][2] for i in (27, 28, 29, 30, 31, 32))
        floor_shift = -foot_min_z + jump_m + 0.068  # 0.068m approximates ankle height when foot sole meets Z=0
        bl_local = [[round(p[0], 5), round(p[1], 5), round(max(0.015, p[2] + floor_shift), 5)] for p in bl_pts]

        hip_c = 0.5 * (np.array(bl_local[23]) + np.array(bl_local[24]))
        sh_c = 0.5 * (np.array(bl_local[11]) + np.array(bl_local[12]))
        l_ank_w = np.array([bl_local[27][0] + tx_rel_m, bl_local[27][1]])
        r_ank_w = np.array([bl_local[28][0] + tx_rel_m, bl_local[28][1]])
        ankle_world_l.append(l_ank_w)
        ankle_world_r.append(r_ank_w)

        # Estimate monocular depth uncertainty from thigh/shin foreshortening variance & z spread
        thigh_l_m = float(np.linalg.norm(np.array(bl_local[23]) - np.array(bl_local[25])))
        shin_l_m = float(np.linalg.norm(np.array(bl_local[25]) - np.array(bl_local[27])))
        expected_limb_m = 0.385
        limb_len_err = abs(thigh_l_m - expected_limb_m) + abs(shin_l_m - expected_limb_m)
        depth_unc = round(min(1.0, 0.25 + limb_len_err * 2.0), 3)

        lh_info = _extract_finger_hinges(f.get("left_hand_rel"), TORSO_TO_METERS)
        rh_info = _extract_finger_hinges(f.get("right_hand_rel"), TORSO_TO_METERS)

        # Pelvis yaw (hips angle relative to frontal X axis)
        hip_vec = np.array(bl_local[23]) - np.array(bl_local[24])
        pelvis_yaw_rad = math.atan2(float(hip_vec[1]), max(float(hip_vec[0]), 1e-4))
        spine_vec = sh_c - hip_c

        out_frames.append({
            "frame_index": idx,
            "t": times[idx],
            "valid": True,
            "interpolated": bool(f.get("interpolated", False)),
            # Separated root: X comes from 2D hip excursion, Z from lower-body elevation/squat; Y=0 (monocular depth omitted)
            "root_translation_m": [round(tx_rel_m, 5), 0.0, round(float(hip_c[2]), 5)],
            "pelvis_yaw_rad": round(pelvis_yaw_rad, 4),
            "spine_tilt_xy_rad": [round(math.atan2(float(spine_vec[0]), max(float(spine_vec[2]), 0.1)), 4), round(math.atan2(-float(spine_vec[1]), max(float(spine_vec[2]), 0.1)), 4)],
            "body_points_local_m": bl_local,
            "left_hand": lh_info,
            "right_hand": rh_info,
            "foot_contact": {
                "left_height_m": round(fl_m, 5),
                "right_height_m": round(fr_m, 5),
                "jump_height_m": round(jump_m, 5),
                "left_planted": False,
                "right_planted": False,
            },
            "face_expr": f.get("face_expr"),
            "confidence": {
                "pose_valid": 1.0,
                "left_hand_detected": lh_info is not None,
                "right_hand_detected": rh_info is not None,
                "monocular_depth_uncertainty": depth_unc,
                "forward_travel_y_available": False,
            },
        })

    # Second pass: compute world ankle horizontal speed & hysteretic foot stance flags
    enter_h_m = 0.032  # ~0.070 TU
    release_h_m = 0.052
    enter_speed_mps = 0.42
    exit_speed_mps = 0.85

    state = {"L": False, "R": False}
    for idx, fr in enumerate(out_frames):
        if not fr["valid"]:
            state = {"L": False, "R": False}
            continue
        dt_prev = max(1e-3, times[idx] - times[max(0, idx - 1)]) if idx > 0 else (1.0 / fps)
        for side, w_list, h_key, pl_key, sp_key in (
            ("L", ankle_world_l, "left_height_m", "left_planted", "left_speed_mps"),
            ("R", ankle_world_r, "right_height_m", "right_planted", "right_speed_mps"),
        ):
            spd = 0.0
            if idx > 0 and np.all(np.isfinite(w_list[idx])) and np.all(np.isfinite(w_list[idx - 1])):
                spd = float(np.linalg.norm(w_list[idx] - w_list[idx - 1]) / dt_prev)
            h_val = float(fr["foot_contact"][h_key] or 0.0)
            if state[side]:
                if h_val > release_h_m or spd > exit_speed_mps:
                    state[side] = False
            else:
                if h_val <= enter_h_m and spd <= enter_speed_mps:
                    state[side] = True
            fr["foot_contact"][pl_key] = state[side]
            fr["foot_contact"][sp_key] = round(spd, 4)

    doc = {
        "schema_version": "1.0",
        "clip_id": clip_id,
        "source_stem": source_stem,
        "source_motion_file": str(mpath.relative_to(ROOT)).replace("\\", "/"),
        "category": category,
        "coordinate_system": "Blender right-handed Z-up (+X anatomical left, -Y subject forward, +Z up)",
        "units": {"length": "meters (torso_m=0.46)", "time": "seconds", "angles": "radians"},
        "fps": round(fps, 3),
        "start_s_in_source": round(float(sub[0]["t"]), 4),
        "end_s_in_source": round(float(sub[-1]["t"]), 4),
        "duration_s": round(times[-1], 4),
        "n_frames": len(out_frames),
        "joint_naming": "MediaPipe Pose 33 body landmarks + 21-point relative left/right hand bend triplets",
        "missing_data_handling": "Undetected pose frames remain valid=false with None fields; undetected hands remain None (zero fabricated mudras).",
        "monocular_depth_disclaimer": (
            "Derived from single-camera RGB recordings. Horizontal X travel and vertical foot clearance come from 2D image coordinates; "
            "forward/back stage depth Y_root is fixed at 0.0 and limb depth components carry explicit `monocular_depth_uncertainty` weights."
        ),
        "frames": out_frames,
    }
    out_path = MOCAP_DIR / f"{clip_id}.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    _ensure_d_temp()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-video-headers", action="store_true")
    args = ap.parse_args()

    inv = audit_motion_inventory(read_video_headers=not args.skip_video_headers)
    print(f"INVENTORY_SAVED: {INVENTORY_OUT} | videos={inv['summary']['total_source_videos']} | motions={inv['summary']['total_extracted_motion_files']}")

    for clip in DEFAULT_CLIPS:
        out_p = extract_intermediate_clip(
            source_stem=clip["source_stem"],
            clip_id=clip["clip_id"],
            start_s=float(clip["start_s"]),
            end_s=float(clip["end_s"]),
            category=clip["category"],
        )
        data = json.loads(out_p.read_text(encoding="utf-8"))
        val_r = sum(1 for fr in data["frames"] if fr["valid"]) / max(len(data["frames"]), 1)
        lp = sum(1 for fr in data["frames"] if fr["foot_contact"]["left_planted"]) / max(len(data["frames"]), 1)
        rp = sum(1 for fr in data["frames"] if fr["foot_contact"]["right_planted"]) / max(len(data["frames"]), 1)
        lh = sum(1 for fr in data["frames"] if fr["confidence"]["left_hand_detected"]) / max(len(data["frames"]), 1)
        rh = sum(1 for fr in data["frames"] if fr["confidence"]["right_hand_detected"]) / max(len(data["frames"]), 1)
        print(f"EXTRACTED {out_p.name}: frames={data['n_frames']}, fps={data['fps']}, valid={val_r:.2f}, planted_L={lp:.2f}, planted_R={rp:.2f}, hand_L={lh:.2f}, hand_R={rh:.2f}")


if __name__ == "__main__":
    main()

