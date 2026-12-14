"""Part G — Verified Dataset Readiness, Licence & Missing-Component Audit (Zero ML Training).

Audits all five datasets downloaded under `data/datasets/` against their live filesystem contents,
verified SHA-256 / archive integrity records, licence & attribution obligations, and the 8 required
components for genuine music-to-Bharatanatyam choreography intelligence (`nritya_motion_annotation_v1`).

Produces:
  - `data/blender/experimental/phase3c1/phase3c1_dataset_readiness.json`
  - `data/blender/experimental/phase3c1/phase3c1_dataset_readiness.md`

Usage:
    .venv\\Scripts\\python.exe scripts/experimental/phase3c1_dataset_audit.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = ROOT / "data" / "datasets"
PHASE3C1_DIR = ROOT / "data" / "blender" / "experimental" / "phase3c1"
SCHEMA_PATH = ROOT / "data" / "schema" / "nritya_motion_annotation.schema.json"

PER_DATASET_CLASSIFICATION = {
    "bharatanatyam_mudra_dataset": {
        "catalogue_id": "bharatanatyam_mudra_jisharajr",
        "dir_name": "bharatanatyam_mudra_dataset",
        "modality": "static_2d_rgb_images",
        "contains_usable_motion": False,
        "contains_only_images": True,
        "contains_facial_expressions": False,
        "contains_hand_mudra_annotations": True,
        "generic_human_motion": False,
        "relevant_to_bharatanatyam": True,
        "commercial_training_safe": True,
        "sharealike_trigger": True,
        "notes": (
            "Static studio images (28,431 images, 50 Hasta taxonomy labels). Valuable for offline hand-shape/classifier "
            "reference or static mudra verification; contains zero 3D joint trajectories, zero transitions, zero audio."
        ),
    },
    "navarasa_indian_classical_facial": {
        "catalogue_id": "zenodo_12094235_navarasa",
        "dir_name": "navarasa_indian_classical_facial",
        "modality": "static_2d_facial_rgb_frames",
        "contains_usable_motion": False,
        "contains_only_images": True,
        "contains_facial_expressions": True,
        "contains_hand_mudra_annotations": False,
        "generic_human_motion": False,
        "relevant_to_bharatanatyam": True,
        "commercial_training_safe": True,
        "sharealike_trigger": False,
        "notes": (
            "Static/augmented 2D facial expression images labeled by 9 Navarasa emotions (`46,561` JPGs). Useful for "
            "future Abhinaya facial classifier/blendshape research only; lacks temporal video, 3D mesh, body, and audio."
        ),
    },
    "indian_classical_dance_expressions_novel": {
        "catalogue_id": "zenodo_12599839_icd_facial",
        "dir_name": "indian_classical_dance_expressions_novel",
        "modality": "static_2d_facial_rgb_frames_and_baseline_cnn",
        "contains_usable_motion": False,
        "contains_only_images": True,
        "contains_facial_expressions": True,
        "contains_hand_mudra_annotations": False,
        "generic_human_motion": False,
        "relevant_to_bharatanatyam": True,
        "commercial_training_safe": True,
        "sharealike_trigger": False,
        "notes": (
            "2D facial expression dataset across Indian classical forms (`28,244` JPGs). Must not be conflated with "
            "full-body Bharatanatyam mocap; requires FaceLandmarker regression before blendshape usage."
        ),
    },
    "cmu_mocap_dance_subset": {
        "catalogue_id": "cmu_mocap_dance_subset",
        "dir_name": "cmu_mocap_dance_subset",
        "modality": "optical_3d_skeleton_asf_amc",
        "contains_usable_motion": True,
        "contains_only_images": False,
        "contains_facial_expressions": False,
        "contains_hand_mudra_annotations": False,
        "generic_human_motion": True,
        "relevant_to_bharatanatyam": False,
        "commercial_training_safe": True,
        "sharealike_trigger": False,
        "notes": (
            "True 120 Hz Vicon 3D skeletal mocap (`3` ASF + `36` AMC takes, modern/latin dance subjects 05, 60, 61). "
            "Strictly generic Western dance motion for physics/biomechanical retargeting tests — NOT Bharatanatyam, zero fingers, zero audio."
        ),
    },
    "aistplusplus_api_metadata": {
        "catalogue_id": "aistplusplus_api_schema",
        "dir_name": "aistplusplus_api_metadata",
        "modality": "loader_api_and_schema_reference_only",
        "contains_usable_motion": False,
        "contains_only_images": False,
        "contains_facial_expressions": False,
        "contains_hand_mudra_annotations": False,
        "generic_human_motion": True,
        "relevant_to_bharatanatyam": False,
        "commercial_training_safe": False,
        "sharealike_trigger": False,
        "notes": (
            "Downloaded Apache-2.0 API/schema reference ONLY (`19` Python files + docs). Zero AIST++ videos or SMPL binaries downloaded "
            "because upstream AIST Dance DB restricts commercial use; AIST++ covers street dance, NOT Bharatanatyam."
        ),
    },
}

REQUIRED_COMPONENTS = [
    ("adavu_level_motion_sequences", "Adavu-level 3D motion sequences", "MISSING (0 public commercial sequences; only 4 local dev mocap clips)"),
    ("tala_jathi_annotations", "Carnatic Tala, Nadai & Jathi structural annotations", "MISSING (schema exists in `data/schema/`, 0 annotated sequences)"),
    ("beat_to_movement_alignment", "Frame-accurate musical beat / samam / sollukattu alignment", "MISSING (CMU & image datasets carry zero synchronized audio)"),
    ("mudra_hand_articulation_sequences", "Temporal 3D finger/wrist articulation + mudra labels", "PARTIAL STATIC ONLY (28k static RGB images only; 0 temporal 3D hand mocap)"),
    ("transition_annotations", "Explicit inter-adavu / stance-transition labels & mechanics", "MISSING"),
    ("dancer_reviewed_quality_labels", "Dancer-reviewed technical execution quality flags", "MISSING"),
    ("music_to_choreography_correspondence", "Paired Carnatic audio + validated 3D choreography corpus", "MISSING"),
    ("teacher_validation", "Pedagogical sign-off (`teacher_validation.status == VERIFIED`)", "MISSING (0 teacher-validated sequences)"),
]


def main() -> None:
    PHASE3C1_DIR.mkdir(parents=True, exist_ok=True)
    catalogue = json.loads((DATASETS_DIR / "dataset_catalogue.json").read_text(encoding="utf-8"))
    integrity = json.loads((DATASETS_DIR / "dataset_integrity_report.json").read_text(encoding="utf-8"))
    dl_log = json.loads((DATASETS_DIR / "dataset_download_log.json").read_text(encoding="utf-8"))
    schema_exists = SCHEMA_PATH.is_file()

    cat_by_id = {d["id"]: d for d in catalogue["datasets"]}
    dl_by_path = {d["local_path"]: d for d in dl_log["downloads"]}

    audited_acquired = []
    for ds_key, meta in PER_DATASET_CLASSIFICATION.items():
        cat = cat_by_id[meta["catalogue_id"]]
        integ = integrity["datasets"][ds_key]
        ds_dir = DATASETS_DIR / meta["dir_name"]
        disk_exists = ds_dir.is_dir()
        actual_files = sum(1 for p in ds_dir.rglob("*") if p.is_file()) if disk_exists else 0
        sha_records = [
            {"file": k, "sha256": v["sha256"], "bytes": v["size_bytes"]}
            for k, v in dl_by_path.items()
            if f"\\{meta['dir_name']}\\" in k
        ]
        audited_acquired.append({
            "dataset_key": ds_key,
            "catalogue_id": meta["catalogue_id"],
            "name": cat["name"],
            "official_source_url": cat["official_source_url"],
            "publisher": cat["publisher"],
            "license": cat["license"],
            "commercial_permission_class": cat["commercial_permission_class"],
            "attribution_requirements": cat["attribution_requirements"],
            "sharealike_obligation": meta["sharealike_trigger"],
            "disk_verified": disk_exists,
            "extracted_file_count_recorded": integ["extracted_file_count"],
            "live_disk_total_files": actual_files,
            "extracted_total_bytes": integ["extracted_total_bytes"],
            "archive_valid": integ["archive_valid"],
            "corrupt_sample_count": integ.get("corrupt_sample_count", 0),
            "downloaded_file_sha256_count": len(sha_records),
            "classification": {
                "modality": meta["modality"],
                "contains_usable_motion": meta["contains_usable_motion"],
                "contains_only_images": meta["contains_only_images"],
                "contains_facial_expressions": meta["contains_facial_expressions"],
                "contains_hand_mudra_annotations": meta["contains_hand_mudra_annotations"],
                "generic_human_motion": meta["generic_human_motion"],
                "relevant_to_bharatanatyam": meta["relevant_to_bharatanatyam"],
                "commercial_training_safe": meta["commercial_training_safe"],
            },
            "engineering_notes": meta["notes"],
        })

    non_downloaded_audit = [
        {
            "id": d["id"],
            "name": d["name"],
            "license": d["license"],
            "commercial_permission_class": d["commercial_permission_class"],
            "reason_excluded": d["known_limitations"],
        }
        for d in catalogue["datasets"]
        if not d.get("downloaded")
    ]

    report = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 3C.1 Part G — Public Dataset Readiness & Attribution Audit",
        "ml_training_started": False,
        "ready_for_choreography_model_training": False,
        "verdict_audit_process": "PASS WITH LIMITATIONS",
        "verdict_training_readiness": "FAIL",
        "readiness_summary": (
            "Zero generative/choreography training run was started. Across 5 locally verified downloads (~1.33 GB extracted): "
            "3 are static 2D image collections (Mudra + Navarasa/ICD facial), 1 is generic 120Hz Western optical dance mocap "
            "(CMU subjects 05/60/61 without Bharatanatyam posture, mudras, or music), and 1 is loader code/schema only (AIST++ API). "
            "Downloading these resources verifies provenance and schema compatibility only — it does NOT constitute a music-to-Bharatanatyam "
            "training corpus."
        ),
        "schema_contract_verified": schema_exists,
        "acquired_datasets_audit": audited_acquired,
        "excluded_datasets_count": len(non_downloaded_audit),
        "excluded_datasets": non_downloaded_audit,
        "missing_choreography_components": [
            {"id": cid, "component": label, "status": st} for cid, label, st in REQUIRED_COMPONENTS
        ],
        "legal_and_attribution_gates": [
            "Maintain attribution notices for V. Raj & Sajitha (CC-BY-4.0, Zenodo 12094235 & 12599839) and CMU Graphics Lab.",
            "Treat `bharatanatyam_mudra_dataset` strictly as CC-BY-SA-4.0 (ShareAlike applies to adapted image/label derivatives; ignore inaccurate HF mirror MIT metadata).",
            "Do NOT train commercial choreography models on AIST++ media/annotations (`restricted`), FineDance, Motorica, AMASS, DanceDB, InterHand2.6M, or `vibhuti16` (`CC-BY-NC-ND-4.0`) without explicit commercial rights.",
            "Do NOT claim `cmu_mocap_dance_subset` represents Bharatanatyam dance.",
        ],
    }

    out_json = PHASE3C1_DIR / "phase3c1_dataset_readiness.json"
    out_md = PHASE3C1_DIR / "phase3c1_dataset_readiness.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# NRITYA — PHASE 3C.1 PART G: DATASET READINESS & ATTRIBUTION AUDIT",
        "",
        f"- **Audit Verdict:** **{report['verdict_audit_process']}**",
        f"- **Generative Music-to-Bharatanatyam Training Readiness:** **{report['verdict_training_readiness']}** (`ready_for_choreography_model_training = false`)",
        f"- **ML Training Executed:** `false` | **Schema Contract Present (`nritya_motion_annotation.schema.json`):** `{schema_exists}`",
        "",
        "## 1. Acquired Datasets Audit (5 Downloaded Packs on `D:`)",
        "",
        "| Dataset | Usable Motion? | Images Only? | Facial Expr? | Mudra Ann.? | Generic Motion? | Bharatanatyam? | Licence | Commercial Safe? | Live Files (Extracted) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in audited_acquired:
        c = a["classification"]
        md.append(
            f"| `{a['dataset_key']}` | {'Yes' if c['contains_usable_motion'] else 'No'} | "
            f"{'Yes' if c['contains_only_images'] else 'No'} | {'Yes' if c['contains_facial_expressions'] else 'No'} | "
            f"{'Yes' if c['contains_hand_mudra_annotations'] else 'No'} | {'Yes' if c['generic_human_motion'] else 'No'} | "
            f"{'Yes' if c['relevant_to_bharatanatyam'] else 'No'} | `{a['license']}` | "
            f"{'**YES**' if c['commercial_training_safe'] else '**NO (API ONLY)**'} | `{a['live_disk_total_files']}` |"
        )
    md.extend([
        "",
        "## 2. Missing Components Required for Genuine Music-to-Bharatanatyam Choreography Generation",
        "",
        "| Required Component | Current Project Status |",
        "|---|---|",
        *[f"| **{label}** | `{st}` |" for _, label, st in REQUIRED_COMPONENTS],
        "",
        "## 3. Licence, Attribution & Honest Scope Boundaries",
        "",
        *[f"- {rule}" for rule in report["legal_and_attribution_gates"]],
        "",
        f"> **Honest Conclusion:** {report['readiness_summary']}",
    ])
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("PHASE3C1_DATASET_AUDIT_OK:", json.dumps({
        "acquired": len(audited_acquired),
        "excluded": len(non_downloaded_audit),
        "all_valid": all(a["disk_verified"] and a["archive_valid"] and a["corrupt_sample_count"] == 0 for a in audited_acquired),
        "ready_for_training": report["ready_for_choreography_model_training"],
    }, indent=2))


if __name__ == "__main__":
    main()

