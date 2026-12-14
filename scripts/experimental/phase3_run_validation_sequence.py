"""Part F — Repeatable Phase 3 Production Validation Suite Runner.

CWD-independent orchestrator covering all 8 required Phase 3 reproducibility stages
plus Schema, Dataset Integrity, and Asset Isolation audits:
  1. body             (Blender 5.3.0 headless -> phase3_validate_body.py)
  2. skeleton         (Blender 5.3.0 headless -> phase3_validate_rig.py + phase3_rig_validate_all.py)
  3. skinning         (Blender 5.3.0 headless -> phase3_skinning.py)
  4. pose_regression  (Blender 5.3.0 headless -> phase3_deformation_tests.py)
  5. clip_regression  (Blender 5.3.0 headless -> phase3_motion_regression.py)
  6. glb_export       (phase3_skeleton_export_test.glb & phase3_skinned_dancer_test.glb)
  7. glb_roundtrip    (Blender GLB re-import verification inside stages 2 & 4)
  8. threejs_runtime  (Node + Three.js 0.160.1 + Chrome WebGL CDP -> phase3_runtime_validate.mjs)
  9. schema           (Draft 2020-12 JSON Schema verification -> phase3_validate_schema.py)
 10. datasets         (License & SHA-256 archive verification -> dataset_integrity_report.json)
 11. isolation        (Protected baseline & production files audit + D: disk & Blender checks)

Usage (from ANY working directory):
    D:\\dance clone\\.venv\\Scripts\\python.exe "D:\\dance clone\\scripts\\experimental\\phase3_run_validation_sequence.py" --mode verify-artifacts
    D:\\dance clone\\.venv\\Scripts\\python.exe "D:\\dance clone\\scripts\\experimental\\phase3_run_validation_sequence.py" --mode rerun-nonblender
    D:\\dance clone\\.venv\\Scripts\\python.exe "D:\\dance clone\\scripts\\experimental\\phase3_run_validation_sequence.py" --mode rerun-all --stage skeleton
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
SCRIPTS_EXP = ROOT / "scripts" / "experimental"
DATASETS_DIR = ROOT / "data" / "datasets"
SCHEMA_DIR = ROOT / "data" / "schema"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

BLENDER_EXE = Path("D:/blender/blender.exe")
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
NODE_EXE = Path(shutil.which("node") or "node")

OUT_SUMMARY = PHASE3_DIR / "phase3_validation_sequence_run.json"

STAGE_DEFINITIONS: list[dict[str, Any]] = [
    {
        "id": "body",
        "title": "1. Body Mesh Topology & Anatomy (Phase 3A)",
        "runner": "blender",
        "command": [str(BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SCRIPTS_EXP / "phase3_validate_body.py"), "--", "--skip-renders"],
        "source_assets": [str(EXP_DIR / "phase1_dancer_apose.blend"), str(PHASE3_DIR / "phase3_body.blend")],
        "expected_outputs": [
            PHASE3_DIR / "phase3_body.blend",
            PHASE3_DIR / "phase3_body.obj",
            PHASE3_DIR / "phase3_body_metrics.json",
            PHASE3_DIR / "phase3_body_validation_report.json",
            PHASE3_DIR / "phase3_body_validation_report.md",
        ],
    },
    {
        "id": "skeleton",
        "title": "2. Production Skeleton & Bone Orientation (Phase 3B)",
        "runner": "blender",
        "command": [str(BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SCRIPTS_EXP / "phase3_validate_rig.py")],
        "source_assets": [str(PHASE3_DIR / "phase3_body.blend"), str(EXP_DIR / "phase2_rigged_dancer.blend"), str(PHASE3_DIR / "phase3_rigged_dancer.blend")],
        "expected_outputs": [
            PHASE3_DIR / "phase3_rigged_dancer.blend",
            PHASE3_DIR / "phase3_bone_mapping_manifest.json",
            PHASE3_DIR / "phase3_rig_validation.json",
            PHASE3_DIR / "phase3_rig_validation_report.json",
            PHASE3_DIR / "phase3_rig_validation_report.md",
        ],
    },
    {
        "id": "skinning",
        "title": "3. Production LBS Skinning & Influence Constraints (Phase 3C)",
        "runner": "blender",
        "command": [str(BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SCRIPTS_EXP / "phase3_skinning.py")],
        "source_assets": [str(PHASE3_DIR / "phase3_rigged_dancer.blend"), str(PHASE3_DIR / "phase3_landmarks.json")],
        "expected_outputs": [
            PHASE3_DIR / "phase3_skin_checkpoint_base.blend",
            PHASE3_DIR / "phase3_skinned_dancer.blend",
            PHASE3_DIR / "phase3_skin_weights_audit.json",
        ],
    },
    {
        "id": "pose_regression",
        "title": "4. 20-Pose Anatomical Stress & Deformation Regression (Phase 3C)",
        "runner": "blender",
        "command": [str(BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SCRIPTS_EXP / "phase3_deformation_tests.py")],
        "source_assets": [str(PHASE3_DIR / "phase3_skinned_dancer.blend")],
        "expected_outputs": [
            PHASE3_DIR / "phase3_skin_deformation_report.json",
            PHASE3_DIR / "phase3_skin_deformation_report.md",
            PHASE3_DIR / "phase3_skin_20pose_sheet.png",
        ],
    },
    {
        "id": "clip_regression",
        "title": "5. Full 600-Frame Four-Clip Motion Regression (Part B)",
        "runner": "blender",
        "command": [str(BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SCRIPTS_EXP / "phase3_motion_regression.py")],
        "source_assets": [
            str(PHASE3_DIR / "phase3_skinned_dancer.blend"),
            str(EXP_DIR / "phase4_2_retarget_01_nattadavu_araimandi.blend"),
            str(EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend"),
            str(EXP_DIR / "phase4_2_retarget_03_thaiyathaihi_combined.blend"),
            str(EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend"),
        ],
        "expected_outputs": [
            PHASE3_DIR / "phase3_full_motion_regression.json",
            PHASE3_DIR / "phase3_motion_defect_frames.json",
            PHASE3_DIR / "phase3_motion_regression_report.md",
            PHASE3_DIR / "phase3_clip_01_regression.mp4",
            PHASE3_DIR / "phase3_clip_02_regression.mp4",
            PHASE3_DIR / "phase3_clip_03_regression.mp4",
            PHASE3_DIR / "phase3_clip_04_regression.mp4",
            PHASE3_DIR / "phase3_worst_frames_montage.png",
        ],
    },
    {
        "id": "glb_export",
        "title": "6. GLB Binary Export Verification (Skeleton & Skinned 9-Pose)",
        "runner": "blender",
        "command": [str(BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SCRIPTS_EXP / "phase3_export_skeleton_test.py")],
        "source_assets": [str(PHASE3_DIR / "phase3_rigged_dancer.blend"), str(PHASE3_DIR / "phase3_skinned_dancer.blend")],
        "expected_outputs": [
            PHASE3_DIR / "phase3_skeleton_export_test.glb",
            PHASE3_DIR / "phase3_skinned_dancer_test.glb",
        ],
    },
    {
        "id": "glb_roundtrip",
        "title": "7. GLB Fresh Blender Re-Import Parity Verification",
        "runner": "blender",
        "command": [str(BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SCRIPTS_EXP / "phase3_export_skeleton_test.py")],
        "source_assets": [str(PHASE3_DIR / "phase3_skeleton_export_test.glb"), str(PHASE3_DIR / "phase3_skinned_dancer_test.glb")],
        "expected_outputs": [
            PHASE3_DIR / "phase3_skeleton_export_validation.json",
            PHASE3_DIR / "phase3_skeleton_export_report.md",
            PHASE3_DIR / "phase3_blender_parity_reference.json",
        ],
    },
    {
        "id": "threejs_runtime",
        "title": "8. Isolated Three.js 0.160.1 WebGL Runtime Parity Lab (Part C)",
        "runner": "node",
        "command": [str(NODE_EXE), str(SCRIPTS_EXP / "phase3_runtime_validate.mjs")],
        "source_assets": [str(PHASE3_DIR / "phase3_skinned_dancer_test.glb"), str(PHASE3_DIR / "phase3_blender_parity_reference.json")],
        "expected_outputs": [
            PHASE3_DIR / "phase3_threejs_validation.json",
            PHASE3_DIR / "phase3_threejs_validation_report.md",
            PHASE3_DIR / "phase3_runtime_pose_comparison.png",
        ],
    },
    {
        "id": "schema",
        "title": "9. Nritya Motion Annotation Schema Validation (Part E)",
        "runner": "venv",
        "command": [str(VENV_PY), str(SCRIPTS_EXP / "phase3_validate_schema.py")],
        "source_assets": [str(SCHEMA_DIR / "nritya_motion_annotation.schema.json"), str(SCHEMA_DIR / "nritya_motion_annotation_v1.json")],
        "expected_outputs": [
            SCHEMA_DIR / "nritya_motion_annotation.schema.json",
            SCHEMA_DIR / "nritya_motion_annotation_v1.json",
            SCHEMA_DIR / "nritya_coordinate_conventions.md",
            SCHEMA_DIR / "nritya_annotation_guidelines.md",
        ],
    },
    {
        "id": "datasets",
        "title": "10. Public Dance Dataset Licensing & Archive Integrity (Part D)",
        "runner": "venv",
        "command": [str(VENV_PY), str(SCRIPTS_EXP / "phase3_download_datasets.py")],
        "source_assets": [],
        "expected_outputs": [
            DATASETS_DIR / "dataset_catalogue.json",
            DATASETS_DIR / "dataset_catalogue.md",
            DATASETS_DIR / "dataset_licenses.md",
            DATASETS_DIR / "dataset_download_log.json",
            DATASETS_DIR / "dataset_integrity_report.json",
        ],
    },
]

PROTECTED_FILES = [
    ROOT / "frontend" / "public" / "models" / "natya_dancer.glb",
    EXP_DIR / "bone_mapping_manifest.json",
    EXP_DIR / "phase1_dancer_apose.blend",
    EXP_DIR / "phase2_rigged_dancer.blend",
    EXP_DIR / "phase4_2_retarget_01_nattadavu_araimandi.blend",
    EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend",
    EXP_DIR / "phase4_2_retarget_03_thaiyathaihi_combined.blend",
    EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend",
]


def _sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(1024 * 512)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _detect_versions() -> dict[str, Any]:
    blender_ver = "UNKNOWN"
    if BLENDER_EXE.is_file():
        out = subprocess.run([str(BLENDER_EXE), "--version"], capture_output=True, text=True, check=False)
        blender_ver = (out.stdout or "").splitlines()[0].strip() if out.stdout else "UNKNOWN"
    node_ver = subprocess.run([str(NODE_EXE), "--version"], capture_output=True, text=True, check=False).stdout.strip()
    git_status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True, check=False).stdout
    three_pkg = json.loads((ROOT / "frontend" / "package.json").read_text(encoding="utf-8")).get("dependencies", {}).get("three", "UNKNOWN")
    return {
        "os": platform.platform(),
        "python_venv": sys.version.split()[0],
        "blender_version": blender_ver,
        "node_version": node_ver,
        "three_package_spec": three_pkg,
        "d_drive_free_gb": round(shutil.disk_usage(ROOT).free / (1024**3), 2),
        "git_tracked_modified": [ln for ln in git_status.splitlines() if not ln.startswith("?? ")],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Repeatable CWD-independent Phase 3 validation sequence runner.")
    ap.add_argument("--mode", choices=("verify-artifacts", "rerun-nonblender", "rerun-all"), default="verify-artifacts")
    ap.add_argument("--stage", default="all", help="Single stage id (e.g. skeleton, threejs_runtime, schema) or 'all'")
    args = ap.parse_args()

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TEMP"] = str(TMP_DIR)
    env["TMP"] = str(TMP_DIR)

    results: list[dict[str, Any]] = []
    for st in STAGE_DEFINITIONS:
        if args.stage != "all" and st["id"] != args.stage:
            continue

        should_run = (args.mode == "rerun-all") or (args.mode == "rerun-nonblender" and st["runner"] in ("venv", "node") and st["id"] != "datasets")
        run_info: dict[str, Any] = {"executed": False, "exit_code": None}
        if should_run:
            proc = subprocess.run(st["command"], cwd=str(ROOT), env=env, capture_output=True, text=True, check=False)
            run_info = {
                "executed": True,
                "exit_code": proc.returncode,
                "tail_stdout": proc.stdout.splitlines()[-8:],
            }
            if proc.returncode != 0:
                run_info["tail_stderr"] = proc.stderr.splitlines()[-8:]

        outputs = []
        missing = []
        for p in st["expected_outputs"]:
            if p.is_file():
                outputs.append({"path": str(p.relative_to(ROOT)), "size_bytes": p.stat().st_size})
            else:
                missing.append(str(p.relative_to(ROOT)))

        stage_ok = (len(missing) == 0) and (not should_run or run_info["exit_code"] == 0)
        results.append({
            "id": st["id"],
            "title": st["title"],
            "runner": st["runner"],
            "command_repro": " ".join(f'"{c}"' if " " in c else c for c in st["command"]),
            "source_assets": st["source_assets"],
            "run_info": run_info,
            "present_outputs": outputs,
            "missing_outputs": missing,
            "status": "PASS" if stage_ok else "MISSING_OR_FAIL",
        })

    protected_status = []
    for p in PROTECTED_FILES:
        if p.is_file():
            protected_status.append({
                "path": str(p.relative_to(ROOT)),
                "exists": True,
                "size_bytes": p.stat().st_size,
                "mtime_utc": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(),
                "sha256": _sha256_short(p),
            })
        else:
            protected_status.append({"path": str(p.relative_to(ROOT)), "exists": False})

    payload = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "stage_filter": args.stage,
        "tool_versions": _detect_versions(),
        "stages": results,
        "protected_assets": protected_status,
        "all_selected_stages_ok": all(r["status"] == "PASS" for r in results),
    }
    OUT_SUMMARY.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary_file": str(OUT_SUMMARY), "all_ok": payload["all_selected_stages_ok"], "stages": [(r["id"], r["status"], len(r["present_outputs"])) for r in results]}, indent=2))
    if not payload["all_selected_stages_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

