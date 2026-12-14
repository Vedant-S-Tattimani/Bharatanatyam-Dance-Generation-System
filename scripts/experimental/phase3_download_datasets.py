"""Part D — Public Dance Dataset Verification, Acquisition, Integrity Audit & Catalogue Builder.

Downloads ONLY verified, license-compliant datasets onto `D:\\dance clone\\data\\datasets\\`
(never overwriting existing datasets, never placing raw media inside source dirs),
verifies archive CRCs / MD5 / SHA-256 hashes and sample readable file formats, and builds:
  - `data/datasets/dataset_catalogue.json`
  - `data/datasets/dataset_catalogue.md`
  - `data/datasets/dataset_licenses.md`
  - `data/datasets/dataset_download_log.json`
  - `data/datasets/dataset_integrity_report.json`

Usage:
    D:\\dance clone\\.venv\\Scripts\\python.exe "scripts/experimental/phase3_download_datasets.py"
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = ROOT / "data" / "datasets"
USER_AGENT = "Nritya-Research-Pipeline/1.0"


def _download_file(url: str, dest: Path, expected_md5: str | None = None) -> dict[str, Any]:
    """Stream download cleanly to D: avoiding C: temp overhead, compute MD5 & SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        # Compute existing file digests rather than silently re-downloading/overwriting
        h256, hmd5 = _hash_file(dest)
        if expected_md5 is None or hmd5 == expected_md5:
            return {
                "url": url,
                "local_path": str(dest.relative_to(ROOT)),
                "status": "SKIPPED_ALREADY_EXISTS_VERIFIED",
                "size_bytes": dest.stat().st_size,
                "sha256": h256,
                "md5": hmd5,
                "md5_match": True if expected_md5 else None,
            }

    tmp_part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    h_sha = hashlib.sha256()
    h_md5 = hashlib.md5()
    total = 0
    with urllib.request.urlopen(req, timeout=180) as resp, tmp_part.open("wb") as fh:
        while True:
            chunk = resp.read(1024 * 512)
            if not chunk:
                break
            fh.write(chunk)
            h_sha.update(chunk)
            h_md5.update(chunk)
            total += len(chunk)
    tmp_part.replace(dest)
    md5_hex = h_md5.hexdigest()
    md5_ok = (md5_hex == expected_md5) if expected_md5 else None
    if expected_md5 and not md5_ok:
        raise ValueError(f"MD5 mismatch for {dest.name}: expected {expected_md5}, got {md5_hex}")
    return {
        "url": url,
        "local_path": str(dest.relative_to(ROOT)),
        "status": "DOWNLOADED",
        "size_bytes": total,
        "sha256": h_sha.hexdigest(),
        "md5": md5_hex,
        "md5_match": md5_ok,
    }


def _hash_file(p: Path) -> tuple[str, str]:
    hs = hashlib.sha256()
    hm = hashlib.md5()
    with p.open("rb") as fh:
        while True:
            b = fh.read(1024 * 512)
            if not b:
                break
            hs.update(b)
            hm.update(b)
    return hs.hexdigest(), hm.hexdigest()


def _verify_and_extract_zip(zip_path: Path, extract_dir: Path) -> dict[str, Any]:
    """Verify ZIP CRC integrity, extract cleanly if not yet extracted, and audit sample files."""
    if not extract_dir.exists() or not any(extract_dir.iterdir()):
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                return {"archive_valid": False, "corrupt_member": bad}
            zf.extractall(extract_dir)
    else:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                return {"archive_valid": False, "corrupt_member": bad}

    all_files = [p for p in extract_dir.rglob("*") if p.is_file()]
    ext_counts: dict[str, int] = {}
    tot_bytes = 0
    for f in all_files:
        ext = f.suffix.lower() or "<no_ext>"
        ext_counts[ext] = ext_counts.get(ext, 0) + 1
        tot_bytes += f.stat().st_size

    # Verify sample readability (images via PIL, text/py via UTF-8 decode)
    sample_verified: list[dict[str, Any]] = []
    corrupt_samples: list[str] = []
    img_samples = [f for f in all_files if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")][:8]
    for im_f in img_samples:
        try:
            with Image.open(im_f) as im:
                im.verify()
            with Image.open(im_f) as im2:
                sample_verified.append({
                    "file": str(im_f.relative_to(ROOT)),
                    "format": im2.format,
                    "size_px": list(im2.size),
                    "mode": im2.mode,
                })
        except Exception as exc:
            corrupt_samples.append(f"{im_f.name}: {exc}")

    if not img_samples:
        for tf in [f for f in all_files if f.suffix.lower() in (".py", ".md", ".json", ".txt")][:5]:
            txt = tf.read_text(encoding="utf-8", errors="replace")
            sample_verified.append({"file": str(tf.relative_to(ROOT)), "bytes": tf.stat().st_size, "lines": len(txt.splitlines())})

    return {
        "archive_valid": True,
        "corrupt_member": None,
        "extracted_file_count": len(all_files),
        "extracted_total_bytes": tot_bytes,
        "extension_breakdown": dict(sorted(ext_counts.items(), key=lambda kv: -kv[1])),
        "sample_files_verified": sample_verified,
        "corrupt_sample_count": len(corrupt_samples),
        "corrupt_samples": corrupt_samples,
    }


def _download_cmu_dance_subset(target_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch verified CMU Graphics Lab Dance Mocap Subjects (`05` Modern Dance, `60`/`61` Salsa, `93` Dance)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    subjects = ("05", "60", "61")
    downloads: list[dict[str, Any]] = []

    for subj in subjects:
        page_url = f"http://mocap.cs.cmu.edu/search.php?subjectnumber={subj}&motion=%25"
        html = urllib.request.urlopen(urllib.request.Request(page_url, headers={"User-Agent": USER_AGENT}), timeout=30).read().decode("utf-8", errors="replace")
        rel_links = sorted(set(re.findall(r'href\s*=\s*["\']?([^"\'\s>]+\.(?:asf|amc))', html, re.I)))
        # Keep skeleton .asf + up to 12 .amc clips per subject
        asfs = [l for l in rel_links if l.lower().endswith(".asf")]
        amcs = [l for l in rel_links if l.lower().endswith(".amc")][:12]
        for rel in [*asfs, *amcs]:
            full_url = f"http://mocap.cs.cmu.edu{rel if rel.startswith('/') else '/' + rel}"
            dest = target_dir / f"subject_{subj}" / Path(rel).name
            dl = _download_file(full_url, dest)
            downloads.append(dl)

    all_files = [p for p in target_dir.rglob("*") if p.is_file()]
    samples = []
    corrupt = []
    for p in all_files[:6]:
        head = p.read_text(encoding="utf-8", errors="replace")[:240]
        if ":version" in head or ":FULLY-SPECIFIED" in head:
            samples.append({"file": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "header_valid": True})
        else:
            corrupt.append(str(p))

    integrity = {
        "archive_valid": len(all_files) > 0 and len(corrupt) == 0,
        "extracted_file_count": len(all_files),
        "extracted_total_bytes": sum(f.stat().st_size for f in all_files),
        "extension_breakdown": {
            ".asf": sum(1 for f in all_files if f.suffix.lower() == ".asf"),
            ".amc": sum(1 for f in all_files if f.suffix.lower() == ".amc"),
        },
        "sample_files_verified": samples,
        "corrupt_sample_count": len(corrupt),
    }
    return downloads, integrity


def _build_full_catalogue() -> list[dict[str, Any]]:
    """Comprehensive catalogue across all 8 required Part D categories with verified live licenses."""
    return [
        {
            "id": "bharatanatyam_mudra_jisharajr",
            "name": "Bharatanatyam Mudra Dataset",
            "category": "3_indian_classical_gesture_mudra",
            "official_source_url": "https://github.com/jisharajr/Bharatanatyam-Mudra-Dataset",
            "publisher": "Jisha Raj R / College of Engineering, Attingal (Ph.D. Research)",
            "download_url": "https://github.com/jisharajr/Bharatanatyam-Mudra-Dataset/archive/refs/heads/master.zip",
            "size_documented": "~703 MB (719,518 KB repo)",
            "file_formats": ["JPG/JPEG"],
            "subjects_or_sequences": "28,431 studio images across 15 subjects (29 Asamyukta + 21 Samyukta Hasta classes)",
            "recording_type": "Controlled studio RGB images",
            "pose_or_skeleton_annotations": "Class labels only (50 mudra classes); no raw 3D keypoints",
            "music_audio_available": False,
            "hand_annotations": "Mudra taxonomy labels (29 single-hand + 21 double-hand Hastas)",
            "camera_configuration": "Single frontal studio camera",
            "license": "CC-BY-SA-4.0",
            "commercial_permission_class": "Open for commercial use (with Attribution + ShareAlike)",
            "commercial_use_permitted": True,
            "redistribution_restrictions": "Permitted under CC-BY-SA-4.0 ShareAlike terms",
            "attribution_requirements": "Credit original authors & distribute adapted dataset/derivatives under CC-BY-SA-4.0",
            "known_limitations": "Static 2D images without temporal transitions or 3D joint ground truth; note HuggingFace mirror (`Samarth0710/bharatanatyam-mudra-dataset`) mislabels as MIT — treat strictly as upstream CC-BY-SA-4.0",
            "scores": {"bharatanatyam": 10, "indian_classical": 10, "hand_detail": 9, "license": 8, "overall": 9.3},
            "downloaded": True,
        },
        {
            "id": "zenodo_12094235_navarasa",
            "name": "An Experimental Dataset for Analyzing Facial Emotions in Indian Classical Dance (NAVARASA)",
            "category": "2_indian_classical_dance",
            "official_source_url": "https://zenodo.org/records/12094235",
            "publisher": "V. Raj, Sajitha (Zenodo DOI record 12094235)",
            "download_url": "https://zenodo.org/api/records/12094235/files/NAVARASA.zip/content",
            "size_documented": "162.11 MB (169,985,458 bytes)",
            "file_formats": ["JPG/PNG inside ZIP"],
            "subjects_or_sequences": "Nine classical Indian dance Navarasa expression classes (original & augmented frames)",
            "recording_type": "RGB video frames / images of classical performers",
            "pose_or_skeleton_annotations": "Navarasa emotion labels (Abhinaya expressions); no raw 3D keypoints",
            "music_audio_available": False,
            "hand_annotations": "None",
            "camera_configuration": "Frontal performance framing",
            "license": "CC-BY-4.0",
            "commercial_permission_class": "Open for commercial use",
            "commercial_use_permitted": True,
            "redistribution_restrictions": "Permitted with attribution under CC-BY-4.0",
            "attribution_requirements": "Credit V. Raj & Sajitha via Zenodo DOI 10.5281/zenodo.12094235",
            "known_limitations": "Facial expressions (Abhinaya) only; lacks body/footwork mocap & audio",
            "scores": {"bharatanatyam": 9, "indian_classical": 10, "facial_expression": 10, "license": 10, "overall": 9.2},
            "downloaded": True,
        },
        {
            "id": "zenodo_12599839_icd_facial",
            "name": "Visual Analysis and Recognition of Facial Expressions in Indian Classical Dance",
            "category": "2_indian_classical_dance",
            "official_source_url": "https://zenodo.org/records/12599839",
            "publisher": "V. Raj, Sajitha (Zenodo DOI record 12599839)",
            "download_url": "https://zenodo.org/api/records/12599839/files/Visual%20Analysis%20and%20Recognition%20of%20Facial%20Expressions%20in%20Indian%20Classical%20Dance%20Using%20a%20Novel%20Dataset.zip/content",
            "size_documented": "254.29 MB (266,644,936 bytes)",
            "file_formats": ["Image frames inside ZIP"],
            "subjects_or_sequences": "Expanded facial expression frames across Indian classical performers",
            "recording_type": "2D facial image frames",
            "pose_or_skeleton_annotations": "Facial Navarasa labels; no 3D mesh landmarks bundled",
            "music_audio_available": False,
            "hand_annotations": "None",
            "camera_configuration": "Monocular frontal face crop/frame",
            "license": "CC-BY-4.0",
            "commercial_permission_class": "Open for commercial use",
            "commercial_use_permitted": True,
            "redistribution_restrictions": "Permitted with attribution under CC-BY-4.0",
            "attribution_requirements": "Credit V. Raj & Sajitha via Zenodo record 12599839",
            "known_limitations": "Focuses on upper face/expression; needs MediaPipe/FaceLandmarker extraction for 52 blendshapes",
            "scores": {"bharatanatyam": 9, "indian_classical": 10, "facial_expression": 9, "license": 10, "overall": 9.0},
            "downloaded": True,
        },
        {
            "id": "cmu_mocap_dance_subset",
            "name": "CMU Graphics Lab Motion Capture Database (Dance Subjects 05, 60, 61 Subset)",
            "category": "4_general_human_dance_motion",
            "official_source_url": "http://mocap.cs.cmu.edu/",
            "publisher": "Carnegie Mellon University Graphics Lab (Vicon Optical Mocap)",
            "download_url": "http://mocap.cs.cmu.edu/subjects/05/05.asf (+ subjects 05, 60, 61 AMC sequences)",
            "size_documented": "~8–15 MB curated dance subset (full DB ~GBs)",
            "file_formats": ["ASF", "AMC"],
            "subjects_or_sequences": "Optical 120 Hz skeletal mocap (Modern Dance Subject 05, Latin/Salsa Subjects 60-61)",
            "recording_type": "12-camera Vicon optical marker motion capture (120 Hz)",
            "pose_or_skeleton_annotations": "True 3D joint angles + root translation (ASF/AMC)",
            "music_audio_available": False,
            "hand_annotations": "Coarse thumb/finger rigid pointers only (lacks 21-joint dexterous finger curl)",
            "camera_configuration": "Multi-camera Vicon optical capture volume",
            "license": "CMU Free-For-All-Uses Permissive Notice",
            "commercial_permission_class": "Open for commercial use (no direct resale of raw data)",
            "commercial_use_permitted": True,
            "redistribution_restrictions": "May not resell raw or converted mocap data directly",
            "attribution_requirements": "Acknowledge Carnegie Mellon University Graphics Lab (`mocap.cs.cmu.edu`)",
            "known_limitations": "Western modern/salsa dances rather than Indian classical postures/mudras; lacks synchronized audio & articulated hands",
            "scores": {"bharatanatyam": 2, "motion_quality": 10, "3d_pose": 10, "license": 9, "overall": 7.8},
            "downloaded": True,
        },
        {
            "id": "aistplusplus_api_schema",
            "name": "AIST++ API & Annotation Schema Tools (API Only)",
            "category": "8_music_dance_synchronization",
            "official_source_url": "https://github.com/google/aistplusplus_api",
            "publisher": "Google Research (Apache-2.0 API); underlying data governed by AIST Dance DB",
            "download_url": "https://github.com/google/aistplusplus_api/archive/refs/heads/main.zip",
            "size_documented": "156 KB API repository",
            "file_formats": ["Python", "README/schema specs"],
            "subjects_or_sequences": "API tools only (full AIST++ dataset has 1,408 sequences / 30 subjects / 10 street dance genres)",
            "recording_type": "9 calibrated multi-view cameras + 3D SMPL + music beats",
            "pose_or_skeleton_annotations": "17 COCO 3D keypoints + SMPL poses in full dataset",
            "music_audio_available": True,
            "hand_annotations": "None in SMPL body-only representation",
            "camera_configuration": "9-view synchronized calibrated array",
            "license": "Apache-2.0 (API code) / AIST Dance DB Terms (Videos & Derived Annotations)",
            "commercial_permission_class": "Restricted / Research-only (commercial use of AIST data requires AIST agreement)",
            "commercial_use_permitted": False,
            "redistribution_restrictions": "Redistribution of AIST video/derived assets prohibited without AIST approval",
            "attribution_requirements": "Cite AIST Dance DB (ISMIR 2019) & AIST++ (ICCV 2021)",
            "known_limitations": "Full dataset barred from unapproved commercial model training; only Apache-2.0 loader API downloaded for format reference",
            "scores": {"bharatanatyam": 2, "music_sync": 10, "3d_pose": 9, "license": 4, "overall": 6.4},
            "downloaded": True,
        },
        {
            "id": "vibhuti16_bharatnatyam_adavus",
            "name": "Bharatnatyam Adavus Video & Mapping Dataset",
            "category": "1_bharatanatyam_dance",
            "official_source_url": "https://huggingface.co/datasets/vibhuti16/bharatnatyam_adavus",
            "publisher": "vibhuti16 (Hugging Face)",
            "download_url": "https://huggingface.co/datasets/vibhuti16/bharatnatyam_adavus",
            "size_documented": "166 files (MP4 clips + `adavus_mapping.xlsx`)",
            "file_formats": ["MP4", "XLSX"],
            "subjects_or_sequences": "Bharatanatyam Adavus categorized across anga, pada, hasta, shiro, drishti, greeva",
            "recording_type": "Monocular RGB dance videos + Excel taxonomy table",
            "pose_or_skeleton_annotations": "Discrete adavu & head/eye/neck mapping labels; no 3D keypoints bundled",
            "music_audio_available": True,
            "hand_annotations": "Textual hasta tags in mapping spreadsheet",
            "camera_configuration": "Single monocular video",
            "license": "CC-BY-NC-ND-4.0",
            "commercial_permission_class": "Non-commercial",
            "commercial_use_permitted": False,
            "redistribution_restrictions": "NC + NoDerivatives prohibits commercial use AND redistributed trained derivatives",
            "attribution_requirements": "Credit author under CC-BY-NC-ND-4.0",
            "known_limitations": "CC-BY-NC-ND-4.0 strictly forbids commercial product use and derivative distribution — NOT downloaded for training",
            "scores": {"bharatanatyam": 10, "indian_classical": 10, "music_sync": 7, "license": 1, "overall": 5.5},
            "downloaded": False,
        },
        {
            "id": "finedance",
            "name": "FineDance: Fine-grained 3D Choreography Dataset",
            "category": "8_music_dance_synchronization",
            "official_source_url": "https://github.com/li-ronghui/FineDance",
            "publisher": "Tsinghua / Li et al. (ICCV 2023)",
            "download_url": "https://github.com/li-ronghui/FineDance",
            "size_documented": "7.7 hours / 22 genres (SMPL-H + music)",
            "file_formats": ["NPY", "WAV", "SMPL-H"],
            "subjects_or_sequences": "Professional dancers across 22 genres (~14.6h with fingers)",
            "recording_type": "Optical mocap + music audio",
            "pose_or_skeleton_annotations": "Full 52-joint SMPL-H body + fingers @ 30fps",
            "music_audio_available": True,
            "hand_annotations": "Yes (MANO hand joints included in SMPL-H)",
            "camera_configuration": "Optical motion capture stage",
            "license": "Software Copyright License for Non-Commercial Scientific Research Purposes",
            "commercial_permission_class": "Non-commercial",
            "commercial_use_permitted": False,
            "redistribution_restrictions": "Non-commercial scientific research only",
            "attribution_requirements": "Cite FineDance (ICCV 2023)",
            "known_limitations": "Includes some Chinese classical/folk & global styles, lacks dedicated Bharatanatyam adavu taxonomy; commercial training barred",
            "scores": {"bharatanatyam": 3, "hand_detail": 9, "music_sync": 10, "license": 2, "overall": 6.2},
            "downloaded": False,
        },
        {
            "id": "motorica_dance",
            "name": "Motorica Dance Dataset",
            "category": "8_music_dance_synchronization",
            "official_source_url": "https://github.com/simonalexanderson/MotoricaDanceDataset",
            "publisher": "Motorica AB / KTH (SIGGRAPH 2023 Listen, Denoise, Action!)",
            "download_url": "https://github.com/simonalexanderson/MotoricaDanceDataset",
            "size_documented": "Multi-hour high-res optical BVH + audio",
            "file_formats": ["BVH", "WAV"],
            "subjects_or_sequences": "Street/hip-hop/pop/casual dance performers synchronized to music",
            "recording_type": "Qualisys optical mocap + studio audio",
            "pose_or_skeleton_annotations": "Exact 3D BVH bone rotations (60–120 fps)",
            "music_audio_available": True,
            "hand_annotations": "Yes (optional finger bone tracks on studio takes)",
            "camera_configuration": "Multi-camera Qualisys optical studio",
            "license": "Motorica Research-Only License",
            "commercial_permission_class": "Non-commercial",
            "commercial_use_permitted": False,
            "redistribution_restrictions": "Commercial use prohibited without prior written Motorica AB license",
            "attribution_requirements": "Cite Alexanderson et al. SIGGRAPH 2023",
            "known_limitations": "Western styles only; commercial prohibited",
            "scores": {"bharatanatyam": 1, "motion_quality": 10, "music_sync": 10, "license": 2, "overall": 5.8},
            "downloaded": False,
        },
        {
            "id": "amass",
            "name": "AMASS: Archive of Motion Capture as Surface Shapes",
            "category": "5_human_3d_pose_estimation",
            "official_source_url": "https://amass.is.tue.mpg.de/",
            "publisher": "Max Planck Institute for Intelligent Systems",
            "download_url": "https://amass.is.tue.mpg.de/download.php (registration required)",
            "size_documented": ">40 hours / 11,000+ motions unified into SMPL+H",
            "file_formats": ["NPZ (SMPL/SMPL+H)"],
            "subjects_or_sequences": "344+ subjects across 15+ unified mocap corpora",
            "recording_type": "Unified optical marker mocap",
            "pose_or_skeleton_annotations": "SMPL/SMPL+H pose parameters + shape betas",
            "music_audio_available": False,
            "hand_annotations": "Subset with SMPL+H / SMPL-X hand articulation",
            "camera_configuration": "Optical multi-camera mocap",
            "license": "MPI-IS Non-Commercial Scientific Research License",
            "commercial_permission_class": "Restricted access",
            "commercial_use_permitted": False,
            "redistribution_restrictions": "Registration wall; non-commercial research/education only",
            "attribution_requirements": "Cite Mahmood et al. ICCV 2019 + underlying corpora",
            "known_limitations": "Requires gated registration & non-commercial terms",
            "scores": {"bharatanatyam": 1, "3d_pose": 10, "license": 2, "overall": 5.2},
            "downloaded": False,
        },
        {
            "id": "dancedb_ucy",
            "name": "DanceDB (University of Cyprus Dance Motion Database)",
            "category": "4_general_human_dance_motion",
            "official_source_url": "http://dancedb.cs.ucy.ac.cy/",
            "publisher": "University of Cyprus VR Lab",
            "download_url": "http://dancedb.cs.ucy.ac.cy/",
            "size_documented": "Hundreds of BVH/C3D ethnic, folk & modern dance takes",
            "file_formats": ["BVH", "C3D", "SMPL (via AMASS)"],
            "subjects_or_sequences": "Multiple dancers (Greek, Salsa, hip-hop, emotional expressiveness)",
            "recording_type": "Optical motion capture",
            "pose_or_skeleton_annotations": "Full 3D BVH skeleton & C3D optical markers",
            "music_audio_available": "Partial / metadata tempo annotations",
            "hand_annotations": "Coarse hand root only",
            "camera_configuration": "Optical motion capture volume",
            "license": "UCY Non-Commercial Scientific Research License",
            "commercial_permission_class": "Non-commercial",
            "commercial_use_permitted": False,
            "redistribution_restrictions": "No commercial use, redistribution, or reverse engineering",
            "attribution_requirements": "Credit UCY VR Lab & Stavrakis et al.",
            "known_limitations": "Folk/European dance repertoire rather than Bharatanatyam; non-commercial",
            "scores": {"bharatanatyam": 2, "motion_quality": 8, "license": 2, "overall": 4.9},
            "downloaded": False,
        },
        {
            "id": "human36m",
            "name": "Human3.6M",
            "category": "6_multi_view_human_mocap",
            "official_source_url": "http://vision.imar.ro/human3.6m/",
            "publisher": "IMAR / Ionescu et al.",
            "download_url": "Registration portal required",
            "size_documented": "3.6 million frames, 11 actors, 17 scenarios",
            "file_formats": ["CDF", "MP4", "3D Joint Coordinates"],
            "subjects_or_sequences": "11 professional actors (everyday poses, walking, waiting)",
            "recording_type": "4 calibrated RGB cameras + Vicon mocap + ToF depth",
            "pose_or_skeleton_annotations": "32-joint 3D positions & Euler angles",
            "music_audio_available": False,
            "hand_annotations": "Minimal (coarse wrist/thumb only)",
            "camera_configuration": "4 calibrated synchronized RGB views",
            "license": "Academic Use Only",
            "commercial_permission_class": "Restricted access",
            "commercial_use_permitted": False,
            "redistribution_restrictions": "Registration approval + academic use only",
            "attribution_requirements": "Cite Ionescu et al. TPAMI 2014",
            "known_limitations": "Everyday actions only; lacks dance choreography & mudras; non-commercial",
            "scores": {"bharatanatyam": 1, "3d_pose": 10, "license": 2, "overall": 4.8},
            "downloaded": False,
        },
        {
            "id": "totalcapture",
            "name": "TotalCapture",
            "category": "6_multi_view_human_mocap",
            "official_source_url": "https://cvssp.org/data/totalcapture/",
            "publisher": "University of Surrey CVSSP",
            "download_url": "https://cvssp.org/data/totalcapture/",
            "size_documented": "~1.9M frames across 8 HD views + IMUs + Vicon",
            "file_formats": ["MP4", "BVH", "IMU", "Vicon MAT"],
            "subjects_or_sequences": "5 subjects (ROM, walking, acting, freestyle)",
            "recording_type": "8 synchronized HD cameras + 13 IMUs + Vicon optical mocap",
            "pose_or_skeleton_annotations": "3D skeletal positions & joint angles (BVH)",
            "music_audio_available": False,
            "hand_annotations": "Coarse hands only",
            "camera_configuration": "8-view calibrated surround array",
            "license": "CVSSP Non-Commercial Research Agreement",
            "commercial_permission_class": "Non-commercial",
            "commercial_use_permitted": False,
            "redistribution_restrictions": "No commercial use, no redistribution",
            "attribution_requirements": "Cite Trumble et al. BMVC 2017",
            "known_limitations": "Zero Indian classical dance; non-commercial",
            "scores": {"bharatanatyam": 1, "multi_view": 10, "license": 2, "overall": 4.9},
            "downloaded": False,
        },
        {
            "id": "freihand",
            "name": "FreiHAND",
            "category": "7_hand_finger_pose",
            "official_source_url": "https://lmb.informatik.uni-freiburg.de/projects/freihand/",
            "publisher": "University of Freiburg LMB",
            "download_url": "https://lmb.informatik.uni-freiburg.de/resources/datasets/Freihand/FreiHAND_pub_v2.zip",
            "size_documented": "~4.3 GB (130,240 training + 3,960 eval images)",
            "file_formats": ["JPG", "JSON (21 3D hand joints + MANO)"],
            "subjects_or_sequences": "Multi-view green-screen & varied backgrounds",
            "recording_type": "8 calibrated multi-view RGB cameras",
            "pose_or_skeleton_annotations": "21 exact 3D hand keypoints + MANO parameters",
            "music_audio_available": False,
            "hand_annotations": "Yes (exact 21-joint 3D finger coordinates)",
            "camera_configuration": "8 calibrated views",
            "license": "Freiburg Non-Commercial Research License",
            "commercial_permission_class": "Non-commercial",
            "commercial_use_permitted": False,
            "redistribution_restrictions": "Strict non-commercial research only",
            "attribution_requirements": "Cite Zimmermann et al. ICCV 2019",
            "known_limitations": "Right-hand focus & everyday grasps; no classical mudra semantics; non-commercial",
            "scores": {"bharatanatyam": 3, "hand_detail": 10, "license": 2, "overall": 5.4},
            "downloaded": False,
        },
        {
            "id": "interhand26m",
            "name": "InterHand2.6M",
            "category": "7_hand_finger_pose",
            "official_source_url": "https://mks0601.github.io/InterHand2.6M/",
            "publisher": "Meta Reality Labs / POSTECH (Moon et al.)",
            "download_url": "https://mks0601.github.io/InterHand2.6M/",
            "size_documented": "2.6M frames (single + interacting two-hand poses)",
            "file_formats": ["PNG", "JSON (3D hand landmarks + MANO)"],
            "subjects_or_sequences": "27 subjects, single & interacting bimanual gestures",
            "recording_type": "80–140 calibrated capture dome cameras",
            "pose_or_skeleton_annotations": "42 exact 3D L+R finger landmarks (very high relevance for Samyukta double-hand Hastas!)",
            "music_audio_available": False,
            "hand_annotations": "Full two-hand 21+21 3D joints",
            "camera_configuration": "High-density calibrated dome",
            "license": "CC-BY-NC-4.0",
            "commercial_permission_class": "Non-commercial",
            "commercial_use_permitted": False,
            "redistribution_restrictions": "Non-commercial only per CC-BY-NC-4.0",
            "attribution_requirements": "Cite Moon et al. ECCV 2020",
            "known_limitations": "Research evaluation only unless separate commercial rights obtained",
            "scores": {"bharatanatyam": 5, "hand_detail": 10, "license": 2, "overall": 6.0},
            "downloaded": False,
        },
        {
            "id": "humanml3d",
            "name": "HumanML3D (Text-to-3D Human Motion)",
            "category": "5_human_3d_pose_estimation",
            "official_source_url": "https://github.com/EricGuo5513/HumanML3D",
            "publisher": "University of Alberta / Guo et al. (CVPR 2022)",
            "download_url": "https://github.com/EricGuo5513/HumanML3D",
            "size_documented": "14,616 motion sequences / 44,970 text descriptions",
            "file_formats": ["NPY (SMPL-based 263-dim features)", "TXT"],
            "subjects_or_sequences": "Derived from AMASS + HumanAct12",
            "recording_type": "Unified optical 3D mocap",
            "pose_or_skeleton_annotations": "22-joint 3D poses + root velocities + foot contacts",
            "music_audio_available": False,
            "hand_annotations": "None (body 22 joints only)",
            "camera_configuration": "Optical mocap",
            "license": "MIT (code/text) + Academic-Only Data inheriting AMASS license",
            "commercial_permission_class": "Non-commercial",
            "commercial_use_permitted": False,
            "redistribution_restrictions": "Derived AMASS vectors restricted to academic non-commercial use",
            "attribution_requirements": "Cite Guo et al. CVPR 2022 + AMASS",
            "known_limitations": "Lacks Indian dance vocabulary & finger joints; commercial barred by upstream AMASS",
            "scores": {"bharatanatyam": 1, "3d_pose": 8, "license": 2, "overall": 4.5},
            "downloaded": False,
        },
        {
            "id": "tanmaykm_indian_dance_forms",
            "name": "Indian Dance Forms Classification (HackerEarth / Kaggle Mirror)",
            "category": "2_indian_classical_dance",
            "official_source_url": "https://huggingface.co/datasets/tanmaykm/indian_dance_forms",
            "publisher": "HackerEarth Contest / Kaggle / HF Community",
            "download_url": "Excluded (licence provenance mismatch)",
            "size_documented": "599 images across 8 Indian classical forms",
            "file_formats": ["JPG"],
            "subjects_or_sequences": "599 web-collected images (including Bharatanatyam)",
            "recording_type": "Uncontrolled stage/web photographs",
            "pose_or_skeleton_annotations": "Style label only",
            "music_audio_available": False,
            "hand_annotations": "None",
            "camera_configuration": "Arbitrary photographer cameras",
            "license": "Licence Unclear (HF metadata tags Apache-2.0, but README states scraped HackerEarth contest images without upstream photo releases)",
            "commercial_permission_class": "Licence unclear",
            "commercial_use_permitted": False,
            "redistribution_restrictions": "Unknown original photograph copyrights — excluded from download/training",
            "attribution_requirements": "Unspecified",
            "known_limitations": "Rejected for training & download due to conflicting Apache-2.0 tag vs unverified scraped contest photos",
            "scores": {"bharatanatyam": 6, "indian_classical": 8, "license": 0, "overall": 3.2},
            "downloaded": False,
        },
        {
            "id": "choreomaster_edgedb",
            "name": "ChoreoMaster & PhantomDance (Research Leads)",
            "category": "8_music_dance_synchronization",
            "official_source_url": "https://github.com/libuyu/PhantomDanceDataset",
            "publisher": "NetEase AI Lab (ChoreoMaster) / Li et al. (PhantomDance AAAI 2022)",
            "download_url": "External GDrive/Baidu links (Excluded: NC / Research-only terms)",
            "size_documented": "ChoreoMaster ~9.9h ballet/pop/modern; PhantomDance 260 sequences",
            "file_formats": ["FBX / NPY / BVH + Audio"],
            "subjects_or_sequences": "Music-choreographed 3D animator/mocap dance performances",
            "recording_type": "Mocap + keyframe 3D animation synced to music",
            "pose_or_skeleton_annotations": "Full 3D skeletal pose tracks",
            "music_audio_available": True,
            "hand_annotations": "Partial depending on clip",
            "camera_configuration": "3D motion capture / animator timeline",
            "license": "Non-Commercial Scientific Research License Only",
            "commercial_permission_class": "Non-commercial",
            "commercial_use_permitted": False,
            "redistribution_restrictions": "Strict non-commercial research use",
            "attribution_requirements": "Cite ChoreoMaster (SIGGRAPH 2021) / DanceFormer (AAAI 2022)",
            "known_limitations": "Not Indian classical dance; non-commercial",
            "scores": {"bharatanatyam": 1, "music_sync": 9, "license": 2, "overall": 4.9},
            "downloaded": False,
        },
    ]


def _write_catalogue_docs(catalogue: list[dict[str, Any]], dl_log: list[dict[str, Any]], integrity_report: dict[str, Any]) -> None:
    # 1. JSON deliverables
    (DATASETS_DIR / "dataset_catalogue.json").write_text(json.dumps({
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_datasets_audited": len(catalogue),
        "downloaded_count": sum(1 for d in catalogue if d["downloaded"]),
        "datasets": catalogue,
    }, indent=2), encoding="utf-8")

    (DATASETS_DIR / "dataset_download_log.json").write_text(json.dumps({
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "downloads": dl_log,
    }, indent=2), encoding="utf-8")

    (DATASETS_DIR / "dataset_integrity_report.json").write_text(json.dumps(integrity_report, indent=2), encoding="utf-8")

    # 2. dataset_licenses.md
    lic_lines = [
        "# NRITYA — PUBLIC DATASET LICENSE & COMMERCIAL CLEARANCE AUDIT",
        "",
        "| Dataset ID | Name | License | Classification | Commercial Training Safe? | Downloaded? | Attribution / Restrictions |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in catalogue:
        lic_lines.append(
            f"| `{d['id']}` | {d['name']} | `{d['license']}` | `{d['commercial_permission_class']}` | "
            f"**{'YES' if d['commercial_use_permitted'] else 'NO'}** | `{'YES' if d['downloaded'] else 'NO'}` | {d['attribution_requirements']} |"
        )
    (DATASETS_DIR / "dataset_licenses.md").write_text("\n".join(lic_lines), encoding="utf-8")

    # 3. dataset_catalogue.md (with 6 Ranked Nritya Recommendations)
    cat_lines = [
        "# NRITYA — PUBLIC MOTION, MUDRA & EXPRESSION DATASET CATALOGUE",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Datasets Audited:** `{len(catalogue)}` across all 8 Part D categories (`{sum(1 for d in catalogue if d['downloaded'])}` downloaded cleanly onto `D:\\dance clone\\data\\datasets\\`)",
        "",
        "## 1. Summary Inventory & Technical Matrix",
        "",
        "| ID | Category | Format | Subjects / Size | Pose / Hand / Audio | Commercial Permission | Downloaded? |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in catalogue:
        cat_lines.append(
            f"| `{d['id']}` | `{d['category']}` | {', '.join(d['file_formats'])} | {d['subjects_or_sequences']} | "
            f"Audio=`{d['music_audio_available']}` | `{d['commercial_permission_class']}` | `{'YES' if d['downloaded'] else 'NO'}` |"
        )

    cat_lines += [
        "",
        "## 2. Downloaded Dataset Integrity Verification",
        "",
        "| Folder | Archive Valid | Extracted Files | Extracted Size (MB) | Corrupt Samples | Notes |",
        "|---|---|---:|---:|---:|---|",
    ]
    for ds_id, info in integrity_report["datasets"].items():
        mb = round(info.get("extracted_total_bytes", 0) / (1024 * 1024), 2)
        cat_lines.append(
            f"| `data\\datasets\\{ds_id}\\` | `{info['archive_valid']}` | {info.get('extracted_file_count', 0)} | {mb:.2f} | {info.get('corrupt_sample_count', 0)} | {list(info.get('extension_breakdown', {}).keys())[:4]} |"
        )

    cat_lines += [
        "",
        "## 3. Ranked Recommendations by Nritya Pipeline Task",
        "",
        "1. **Mudra Recognition (`Asamyukta` & `Samyukta` Hastas):**",
        "   - **Primary (Downloaded, Open Commercial):** `bharatanatyam_mudra_jisharajr` (`CC-BY-SA-4.0`, 28,431 images across 50 Bharatanatyam Hastas — ideal for training custom mudra classifiers & extracting 21-joint MediaPipe HandLandmarker canonical curl targets).",
        "   - **Secondary (Research Only):** `interhand26m` / `freihand` for generic 3D finger kinematic priors during evaluation ONLY (barred from commercial weights).",
        "2. **Bharatanatyam Facial Expression (`Abhinaya / Navarasa`):**",
        "   - **Primary (Downloaded, Open Commercial):** `zenodo_12094235_navarasa` (`CC-BY-4.0`, 162 MB) + `zenodo_12599839_icd_facial` (`CC-BY-4.0`, 254 MB) — ideal to drive ARKit 52 blendshapes / eye gaze semantics via FaceLandmarker distillation.",
        "3. **Bharatanatyam Full-Body Adavu & Jathi Recognition:**",
        "   - **Critical Honest Gap Found:** Zero large-scale *open-commercial 3D skeletal Bharatanatyam Adavu datasets* exist publicly today (`vibhuti16/bharatnatyam_adavus` carries `CC-BY-NC-ND-4.0` prohibiting commercial use/derivatives). **Recommendation:** Follow the Part E low-cost studio protocol to capture proprietary teacher-validated Bharatanatyam Adavus (`tala` + `jathi` + calibrated multi-view RGB + foot contact) rather than tainting production weights with `NC-ND` data.",
        "4. **3D Body Pose Estimation & Motion Retargeting:**",
        "   - **Primary Downloaded Skeletal Mocap:** `cmu_mocap_dance_subset` (`http://mocap.cs.cmu.edu/` optical `.asf/.amc` 120 Hz dance trajectories — clean open commercial terms with attribution) for retargeting smoothness benchmarks, supplemented in pure non-commercial academic R&D by `aistplusplus`, `totalcapture`, `human36m`.",
        "5. **Music-Dance Synchronization & Timing (`Tala / Beat`):**",
        "   - **Reference Schema (Downloaded Code Only):** `aistplusplus_api_schema` (`Apache-2.0` API loader) demonstrates synchronized beat/tempo + 3D pose structure; `finedance` & `motorica_dance` are Research-Only baselines. Pair Nritya's existing audio onset/tala analyzer cleanly with our **Part E `nritya_motion_annotation_v1` schema** for true Carnatic `Tala/Avartanam/Akshara` sync.",
        "6. **Future Choreography Generation Model:**",
        "   - **Recommended Path:** Pre-train generic biomechanical kinematics on open commercial mocap (`cmu_mocap_dance_subset` + lawful custom captures per Part E) -> condition on open mudra priors (`jisharajr`, `CC-BY-SA-4.0`) and `Navarasa` (`CC-BY-4.0`) -> fine-tune strictly on first-party consented Bharatanatyam recordings adhering to Part E (`nritya_motion_annotation.schema.json`).",
    ]
    (DATASETS_DIR / "dataset_catalogue.md").write_text("\n".join(cat_lines), encoding="utf-8")


def main() -> None:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    disk_free_gb = shutil.disk_usage(DATASETS_DIR).free / (1024**3)
    if disk_free_gb < 10.0:
        raise RuntimeError(f"Low D: free disk space ({disk_free_gb:.2f} GB < 10 GB safety limit)")

    dl_log: list[dict[str, Any]] = []
    integrity_datasets: dict[str, Any] = {}

    # 1. Zenodo 12094235 (NAVARASA, CC-BY-4.0, 162 MB)
    d1_dir = DATASETS_DIR / "navarasa_indian_classical_facial"
    d1_zip = d1_dir / "NAVARASA.zip"
    dl1 = _download_file(
        "https://zenodo.org/api/records/12094235/files/NAVARASA.zip/content",
        d1_zip,
        expected_md5="05a8cb1eaa1ab3c69449cc81386120d0",
    )
    dl_log.append(dl1)
    integrity_datasets["navarasa_indian_classical_facial"] = _verify_and_extract_zip(d1_zip, d1_dir / "extracted")
    print("DATASET_OK: navarasa_indian_classical_facial", integrity_datasets["navarasa_indian_classical_facial"]["extracted_file_count"], "files")

    # 2. Zenodo 12599839 (ICD Facial Expressions, CC-BY-4.0, 254 MB)
    d2_dir = DATASETS_DIR / "indian_classical_dance_expressions_novel"
    d2_zip = d2_dir / "icd_facial_expressions.zip"
    dl2 = _download_file(
        "https://zenodo.org/api/records/12599839/files/Visual%20Analysis%20and%20Recognition%20of%20Facial%20Expressions%20in%20Indian%20Classical%20Dance%20Using%20a%20Novel%20Dataset.zip/content",
        d2_zip,
        expected_md5="82c2edd751f5f3d5abbe85e11d0c49e8",
    )
    dl_log.append(dl2)
    integrity_datasets["indian_classical_dance_expressions_novel"] = _verify_and_extract_zip(d2_zip, d2_dir / "extracted")
    print("DATASET_OK: indian_classical_dance_expressions_novel", integrity_datasets["indian_classical_dance_expressions_novel"]["extracted_file_count"], "files")

    # 3. GitHub jisharajr/Bharatanatyam-Mudra-Dataset (CC-BY-SA-4.0, ~703 MB)
    d3_dir = DATASETS_DIR / "bharatanatyam_mudra_dataset"
    d3_zip = d3_dir / "Bharatanatyam-Mudra-Dataset-master.zip"
    dl3 = _download_file(
        "https://github.com/jisharajr/Bharatanatyam-Mudra-Dataset/archive/refs/heads/master.zip",
        d3_zip,
    )
    dl_log.append(dl3)
    integrity_datasets["bharatanatyam_mudra_dataset"] = _verify_and_extract_zip(d3_zip, d3_dir / "extracted")
    print("DATASET_OK: bharatanatyam_mudra_dataset", integrity_datasets["bharatanatyam_mudra_dataset"]["extracted_file_count"], "files")

    # 4. CMU Graphics Lab Dance Mocap Subset (Subjects 05, 60, 61 ASF/AMC)
    d4_dir = DATASETS_DIR / "cmu_mocap_dance_subset"
    cmu_dls, cmu_int = _download_cmu_dance_subset(d4_dir)
    dl_log.extend(cmu_dls)
    integrity_datasets["cmu_mocap_dance_subset"] = cmu_int
    print("DATASET_OK: cmu_mocap_dance_subset", cmu_int["extracted_file_count"], "files")

    # 5. Google AIST++ API Codebase (Apache-2.0 Schema & Loader Reference Only — 156 KB)
    d5_dir = DATASETS_DIR / "aistplusplus_api_metadata"
    d5_zip = d5_dir / "aistplusplus_api-main.zip"
    dl5 = _download_file(
        "https://github.com/google/aistplusplus_api/archive/refs/heads/main.zip",
        d5_zip,
    )
    dl_log.append(dl5)
    integrity_datasets["aistplusplus_api_metadata"] = _verify_and_extract_zip(d5_zip, d5_dir / "extracted")
    print("DATASET_OK: aistplusplus_api_metadata", integrity_datasets["aistplusplus_api_metadata"]["extracted_file_count"], "files")

    integrity_report = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "disk_free_gb_after_gb": round(shutil.disk_usage(DATASETS_DIR).free / (1024**3), 2),
        "all_archives_valid": all(v["archive_valid"] and v["corrupt_sample_count"] == 0 for v in integrity_datasets.values()),
        "datasets": integrity_datasets,
    }

    catalogue = _build_full_catalogue()
    _write_catalogue_docs(catalogue, dl_log, integrity_report)

    print("PHASE3_DATASETS_OK:", json.dumps({
        "audited_count": len(catalogue),
        "downloaded_datasets": list(integrity_datasets.keys()),
        "all_valid": integrity_report["all_archives_valid"],
        "file_counts": {k: v["extracted_file_count"] for k, v in integrity_datasets.items()},
        "disk_free_gb_after": integrity_report["disk_free_gb_after_gb"],
    }, indent=2))
    if not integrity_report["all_archives_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

