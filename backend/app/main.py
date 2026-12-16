"""
main.py – FastAPI service for Nritya Bharatanatyam choreography generation.

Endpoints:
  GET  /api/health                  – Health, CUDA GPU status, and loaded catalogue summary
  GET  /api/catalogue               – List adavu categories, phrase units, and quality rules
  POST /api/catalogue/rebuild       – Rebuild data/catalogue/catalogue.json (localhost or admin token only)
  POST /api/choreography/generate   – Analyze uploaded song audio/video & return synchronized choreography
  GET  /api/choreography/{job_id}   – Fetch a previously generated choreography JSON by job ID
  POST /api/choreography/{job_id}/render – Render a saved job into an MP4 animation
  GET  /api/jobs                    – List recent generations
  GET  /api/model-info              – Trained mudra and recorded-join prior status and metrics
  GET  /api/reference-model          – FBX sculpt atlas and auto-rig metadata (when present)
  GET  /api/reference-model/atlas    – Transparent 4x4 turntable atlas PNG bytes
  GET  /api/reference-model/glb      – Auto-rigged skinned GLB bytes (when present)
  GET  /api/demo-audio              – Bundled demo excerpt (when present)
  GET  /                            – Nritya web studio (when frontend is installed)

Environment variables:
  NRITYA_ADMIN_TOKEN   – When set, required in the X-Admin-Token header for catalogue rebuilds.
  NRITYA_CORS_ORIGINS  – Comma-separated allowed origins (defaults to localhost:8000).
"""

from __future__ import annotations

import functools
import json
import logging
import mimetypes
import os
import re
import secrets
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import soundfile as sf
import torch

from app.audio.analyzer import UnreadableAudioError, analyze_audio
from app.audio.realign import realign_grid
from app.audio.tala import get_tala
from app.catalogue.builder import build_catalogue, load_catalogue
from app.motion.mudra import MudraClassifier, annotation_summary, load_annotations
from app.motion.preview import render_choreography_video
from app.motion.refiner import MotionRefiner
from app.motion.transition_prior import TransitionPrior
from app.planner.choreographer import NoMatchingPhrasesError, plan_choreography

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]

# New job IDs are uuid4().hex[:12]; reads also accept legacy safe filename tokens.
JOB_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
ALLOWED_MEDIA_SUFFIXES = frozenset(
    {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".mp4", ".mov", ".mkv", ".webm"}
)
VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".mkv", ".webm"})
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
SUMMARY_SUFFIX = ".summary.json"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
DEFAULT_CORS_ORIGINS = ("http://127.0.0.1:8000", "http://localhost:8000")
ADMIN_TOKEN_ENV = "NRITYA_ADMIN_TOKEN"
CORS_ORIGINS_ENV = "NRITYA_CORS_ORIGINS"

_rebuild_lock = threading.Lock()
_render_lock = threading.Lock()


class GridRealignment(BaseModel):
    delta_ms: int = Field(strict=True, ge=-250, le=250)


def _ensure_d_drive_scratch(tmp_dir: Path) -> None:
    """Keep scratch files and model caches on D: when the repo lives on D:."""
    if ROOT.drive.upper() == "D:":
        tmp_dir.mkdir(parents=True, exist_ok=True)
        torch_dir = ROOT / "models" / "weights" / "torch_cache"
        torch_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TORCH_HOME", str(torch_dir))
        os.environ["TMP"] = str(tmp_dir)
        os.environ["TEMP"] = str(tmp_dir)


@functools.lru_cache(maxsize=1)
def _cuda_info() -> tuple[bool, str | None]:
    """CUDA availability is fixed for the life of the process, so query it once."""
    if not torch.cuda.is_available():
        return False, None
    return True, torch.cuda.get_device_name(0)


def _validate_job_id(job_id: str) -> str:
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="Invalid job_id")
    return job_id


def _media_suffix(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_MEDIA_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type. Allowed: {', '.join(sorted(ALLOWED_MEDIA_SUFFIXES))}",
        )
    return suffix


def _save_upload(upload: UploadFile, destination: Path, max_bytes: int = MAX_UPLOAD_BYTES) -> None:
    """Stream the upload to disk, rejecting it once it exceeds the size limit."""
    written = 0
    with destination.open("wb") as out:
        while chunk := upload.file.read(UPLOAD_CHUNK_BYTES):
            written += len(chunk)
            if written > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload exceeds the {max_bytes // (1024 * 1024)} MB limit",
                )
            out.write(chunk)


def _read_json_dict(path: Path) -> dict[str, Any]:
    """Return the JSON object at path, or an empty dict if it is missing or invalid."""
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON via a temp file so readers never observe a partial file."""
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    tmp_path.replace(path)


def _summary_from_job(job_id: str, data: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job_id,
        "source_file": (data.get("audio_analysis") or {}).get("source_file"),
        "song_bpm": data.get("song_bpm"),
        "tala": data.get("tala"),
        "duration_s": data.get("duration_s"),
        "phrase_count": data.get("phrase_count"),
        "adavus_used": data.get("adavus_used", []),
    }


def _persist_generated_job(out_dir: Path, job_id: str, result: dict[str, Any]) -> None:
    """Publish the job last; history must never see a failed or half-written generation."""
    job_path = out_dir / f"{job_id}.json"
    summary_path = out_dir / f"{job_id}{SUMMARY_SUFFIX}"
    try:
        _write_json_atomic(summary_path, _summary_from_job(job_id, result))
        _write_json_atomic(job_path, result)
    except Exception:
        for path in (job_path, summary_path):
            for artifact in (path.with_name(path.name + ".tmp"), path):
                try:
                    artifact.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not clean up incomplete job file %s", artifact.name, exc_info=True)
        raise


def _generation_response(result: dict[str, Any], analysis: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": result["job_id"],
        "song_bpm": result["song_bpm"],
        "tala": result["tala"],
        "separation_backend": result["separation_backend"],
        "beat_source": result["beat_source"],
        "affect": result.get("affect"),
        "affect_timeline": result.get("affect_timeline"),
        "musical_patterns": analysis.get("musical_patterns"),
        "include_unconfirmed": result["include_unconfirmed"],
        "excluded_stems": result["excluded_stems"],
        "fps": result["fps"],
        "duration_s": result["duration_s"],
        "n_frames": result["n_frames"],
        "phrase_count": result["phrase_count"],
        "phrase_plan": result["phrase_plan"],
        "sequence_search": result["sequence_search"],
        "adavus_used": result["adavus_used"],
        "source_stems_used": result["source_stems_used"],
        "frame_quantization_check_ms": result["frame_quantization_check_ms"],
        "planned_foot_strikes_vs_beats": result["planned_foot_strikes_vs_beats"],
        "transition_metrics": result["transition_metrics"],
        "mudra_planning": result["mudra_planning"],
        "transition_planning": result["transition_planning"],
        "motion_refinement": result.get("motion_refinement"),
        "timeline_events": result["timeline_events"],
        "frames": result["frames"],
    }


def _require_admin(request: Request) -> None:
    """Gate destructive catalogue rebuilds behind a token, or localhost when no token is set."""
    expected = os.environ.get(ADMIN_TOKEN_ENV, "")
    if expected:
        supplied = request.headers.get("x-admin-token", "")
        if secrets.compare_digest(supplied, expected):
            return
        raise HTTPException(status_code=403, detail="Invalid or missing X-Admin-Token")
    client_host = request.client.host if request.client else ""
    if client_host in LOOPBACK_HOSTS:
        return
    raise HTTPException(
        status_code=403,
        detail=f"Rebuild is restricted to localhost unless {ADMIN_TOKEN_ENV} is set",
    )


def _cors_origins() -> list[str]:
    raw = os.environ.get(CORS_ORIGINS_ENV, "")
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


def _load_job_summary(job_file: Path) -> dict[str, Any] | None:
    """Prefer the small summary sidecar; fall back to the full job for legacy jobs."""
    summary = _read_json_dict(job_file.with_name(job_file.stem + SUMMARY_SUFFIX))
    if summary:
        return summary
    data = _read_json_dict(job_file)
    if not data:
        return None
    return _summary_from_job(data.get("job_id") or job_file.stem, data)


def _has_source(out_dir: Path, job_id: str) -> bool:
    return any((out_dir / job_id).glob("source.*"))


def create_app(
    root: Path = ROOT,
    catalogue_path: Path | None = None,
    output_dir: Path | None = None,
    *,
    frontend_dist: Path | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    tmp_dir = root / "data" / ".tmp"
    _ensure_d_drive_scratch(tmp_dir)
    cat_path = catalogue_path or (root / "data" / "catalogue" / "catalogue.json")
    out_dir = output_dir or (root / "data" / "output")
    frontend_dir = root / "frontend"
    dist_dir = frontend_dist if frontend_dist is not None else frontend_dir / "dist"
    assets_dir = frontend_dir / "assets"
    demo_audio_path = root / "data" / "samples" / "demo.mp3"
    model_path = root / "models" / "mudra_landmark_classifier.joblib"
    model_meta_path = root / "models" / "mudra_landmark_classifier.json"
    mudra_annotation_path = root / "data" / "catalogue" / "mudra_annotations.json"
    reference_dir = root / "data" / "imported_models" / "bharathanatyam-dancer" / "derived"
    reference_atlas_path = reference_dir / "bharatanatyam_turntable_atlas_4x4_512.png"
    reference_manifest_path = reference_dir / "bharatanatyam_turntable_manifest.json"
    reference_glb_path = reference_dir / "bharatanatyam_dancer_rigged.glb"
    reference_rig_manifest_path = reference_dir / "bharatanatyam_rig_manifest.json"
    classifier = MudraClassifier(model_path, model_meta_path)
    transition_prior = TransitionPrior(
        root / "models" / "transition_prior.joblib",
        root / "models" / "transition_prior.json",
        root / "data" / "catalogue" / "transition_features.json",
    )
    motion_refiner = MotionRefiner(
        root / "models" / "motion_refiner.pt",
        root / "models" / "motion_refiner.json",
    )
    catalogue_cache: dict[str, Any] = {"mtime_ns": None, "data": None}

    def _model_info() -> dict[str, Any]:
        return {
            "available": classifier.available,
            "version": classifier.version if classifier.available else None,
            "load_error": classifier.load_error,
            "metadata": classifier.metadata or None,
            "annotations": annotation_summary(root, mudra_annotation_path),
            "transition_prior": transition_prior.status(),
            "motion_refiner": {
                "available": motion_refiner.available,
                "version": motion_refiner.version if motion_refiner.available else None,
                "metrics": motion_refiner.metrics if motion_refiner.available else None,
            },
        }

    def _reference_info() -> dict[str, Any]:
        """Describe the local derived sculpt atlas and optional auto-rig."""
        available = reference_atlas_path.is_file()
        manifest = _read_json_dict(reference_manifest_path)
        grid = manifest.get("grid") if isinstance(manifest.get("grid"), dict) else None
        rig_manifest = _read_json_dict(reference_rig_manifest_path)
        rigged = reference_glb_path.is_file() and bool(rig_manifest)
        return {
            "available": available,
            "atlas_url": "/api/reference-model/atlas" if available else None,
            "atlas_file": reference_atlas_path.name if available else None,
            "frame_count": manifest.get("frame_count") if available else None,
            "grid": grid if available else None,
            "tile_size": manifest.get("tile_size") if available else None,
            "basis": "Static FBX sculpt turntable; no armature, animation, or recorded dance motion.",
            "rigged": rigged,
            "rig": {
                "available": rigged,
                "glb_url": "/api/reference-model/glb" if rigged else None,
                "glb_file": reference_glb_path.name if rigged else None,
                "manifest": rig_manifest if rigged else None,
            },
        }

    def _get_catalogue() -> dict[str, Any]:
        """Return the catalogue, re-parsing only when the file on disk changes."""
        if not cat_path.is_file():
            return build_catalogue(root, out_path=cat_path)
        mtime_ns = cat_path.stat().st_mtime_ns
        if catalogue_cache["mtime_ns"] != mtime_ns:
            catalogue_cache["data"] = load_catalogue(cat_path)
            catalogue_cache["mtime_ns"] = mtime_ns
        return catalogue_cache["data"]

    app = FastAPI(title="Nritya Bharatanatyam Choreography API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        cat_summary: dict[str, Any] = {"loaded": cat_path.is_file(), "total_units": 0, "adavu_categories": []}
        if cat_path.is_file():
            c = _get_catalogue()
            cat_summary = {
                "loaded": True,
                "total_units": c.get("total_units", 0),
                "adavu_categories": c.get("adavu_categories", []),
            }
        cuda_available, gpu_name = _cuda_info()
        return {
            "status": "ok",
            "cuda_available": cuda_available,
            "gpu_name": gpu_name,
            "catalogue": cat_summary,
            "frontend_available": (dist_dir / "index.html").is_file()
            or (frontend_dir / "index.html").is_file(),
            "demo_audio_available": demo_audio_path.is_file(),
            "mudra_model": {
                "available": classifier.available,
                "version": classifier.version if classifier.available else None,
                "annotations": annotation_summary(root, mudra_annotation_path),
            },
            "transition_prior": {
                "available": transition_prior.available,
                "version": transition_prior.version if transition_prior.available else None,
                "summaries_available": transition_prior.summaries_available,
            },
            "reference_model": _reference_info(),
        }

    @app.get("/api/catalogue")
    def get_catalogue_summary(include_units: bool = False, include_unconfirmed: bool = False) -> dict[str, Any]:
        c = _get_catalogue()
        if not include_unconfirmed:
            units = [u for u in c.get("units", []) if u.get("confirmed", True)]
            filtered = {**c, "units": units, "total_units": len(units)}
            return filtered if include_units else {k: v for k, v in filtered.items() if k != "units"}
        if include_units:
            return c
        return {k: v for k, v in c.items() if k != "units"}

    @app.post("/api/catalogue/rebuild")
    def rebuild_catalogue_endpoint(
        request: Request,
        min_segment_s: float = Query(2.0, gt=0, le=60),
        min_hand_ratio: float = Query(0.50, ge=0, le=1),
        max_scale_cv: float = Query(0.12, gt=0, le=1),
        phrase_beats: int = Query(8, ge=1, le=64),
    ) -> dict[str, Any]:
        _require_admin(request)
        with _rebuild_lock:
            c = build_catalogue(
                root,
                out_path=cat_path,
                min_segment_s=min_segment_s,
                min_hand_ratio=min_hand_ratio,
                max_scale_cv=max_scale_cv,
                target_phrase_beats=phrase_beats,
            )
        return {k: v for k, v in c.items() if k != "units"}

    def _compose_job(analysis: dict[str, Any], catalogue: dict[str, Any], recipe: dict[str, Any]) -> dict[str, Any]:
        annotations = load_annotations(root, mudra_annotation_path)
        return plan_choreography(
            audio_analysis=analysis, catalogue=catalogue, root=root,
            fps=recipe["fps"], allowed_adavus=set(recipe["allowed_adavus"]) or None,
            include_unconfirmed=recipe["include_unconfirmed"], exclude_stems=set(recipe["exclude_stems"]),
            seed=recipe["seed"], mudra_annotations=annotations or None,
            transition_prior=transition_prior if transition_prior.available else None,
            motion_refiner=motion_refiner if motion_refiner.available else None,
        )

    @app.post("/api/choreography/generate")
    def generate_choreography(
        file: UploadFile = File(...),
        tala: str = Form("adi"),
        use_demucs: bool = Form(True),
        sam_beat_index: int | None = Form(None, ge=0),
        tempo_scale: float = Form(1.0, gt=0, le=4.0),
        offset_ms: float = Form(0.0, ge=-10000, le=10000),
        fps: float = Form(30.0, gt=0, le=120),
        allowed_adavus: str = Form(""),
        include_unconfirmed: bool = Form(False),
        exclude_stems: str = Form(""),
        seed: int = Form(42, ge=0, le=2**32 - 1),
    ) -> dict[str, Any]:
        cat = _get_catalogue()
        if not cat.get("units"):
            raise HTTPException(status_code=400, detail="Catalogue has zero phrase units.")

        suffix = _media_suffix(file.filename)
        try:
            get_tala(tala)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        tmp_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        job_id = uuid.uuid4().hex[:12]
        upload_name = Path((file.filename or "").replace("\\", "/")).name
        upload_stem = Path(upload_name).stem
        tmp_media = tmp_dir / f"{job_id}{suffix}"
        job_dir = out_dir / job_id
        video_upload = suffix in VIDEO_SUFFIXES
        source_media = job_dir / ("source.wav" if video_upload else f"source{suffix}")

        # Always exclude matching source clip stem so dataset test songs never reuse their own motion
        excluded_set = {s.strip() for s in exclude_stems.split(",") if s.strip()}
        if upload_stem:
            excluded_set.add(upload_stem)

        owns_job_dir = False
        try:
            if (
                (out_dir / f"{job_id}.json").exists()
                or (out_dir / f"{job_id}{SUMMARY_SUFFIX}").exists()
                or tmp_media.exists()
            ):
                raise HTTPException(status_code=409, detail="Please retry to allocate a new job ID.")
            job_dir.mkdir(exist_ok=False)
            owns_job_dir = True
            _save_upload(file, tmp_media)
            if not video_upload:
                shutil.copyfile(tmp_media, source_media)
            analysis, audio, sample_rate = analyze_audio(
                tmp_media,
                tala_name=tala,
                use_demucs=use_demucs,
                sam_beat_index=sam_beat_index,
                tempo_scale=tempo_scale,
                offset_ms=offset_ms,
            )
            if video_upload:
                # Keep only the decoded soundtrack; never retain an uploaded camera/video stream.
                sf.write(str(source_media), audio, sample_rate, subtype="PCM_16")
            analysis["source_file"] = upload_name
            recipe = {
                "fps": fps, "allowed_adavus": sorted({a.strip() for a in allowed_adavus.split(",") if a.strip()}),
                "include_unconfirmed": include_unconfirmed, "exclude_stems": sorted(excluded_set), "seed": seed,
            }
            choreo = _compose_job(analysis, cat, recipe)
            result = {"job_id": job_id, "audio_analysis": analysis, "generation_recipe": recipe, **choreo}
            response = _generation_response(result, analysis)
            _persist_generated_job(out_dir, job_id, result)
        except (NoMatchingPhrasesError, UnreadableAudioError) as exc:
            if owns_job_dir:
                shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except HTTPException:
            if owns_job_dir:
                shutil.rmtree(job_dir, ignore_errors=True)
            raise
        except Exception:
            if owns_job_dir:
                shutil.rmtree(job_dir, ignore_errors=True)
            logger.exception("Choreography generation failed for upload %s", file.filename)
            raise HTTPException(status_code=500, detail="Choreography generation failed; see server logs.")
        finally:
            if owns_job_dir:
                try:
                    tmp_media.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not clean up temporary upload for job %s", job_id, exc_info=True)

        return response

    @app.get("/api/choreography/{job_id}")
    def get_choreography_job(job_id: str) -> dict[str, Any]:
        _validate_job_id(job_id)
        job_file = out_dir / f"{job_id}.json"
        if not job_file.is_file():
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        data = json.loads(job_file.read_text(encoding="utf-8"))
        data["source_available"] = _has_source(out_dir, job_id)
        return data

    @app.post("/api/choreography/{job_id}/realign")
    def realign_choreography(job_id: str, request: GridRealignment) -> dict[str, Any]:
        prior = get_choreography_job(job_id)
        recipe = prior.get("generation_recipe")
        if not isinstance(recipe, dict):
            raise HTTPException(status_code=409, detail="Generate this recording once in the current Studio before adjusting its grid.")
        source_dir = out_dir / job_id
        sources = sorted(
            p for p in source_dir.glob("source.*")
            if p.is_file() and p.suffix.lower() in ALLOWED_MEDIA_SUFFIXES - VIDEO_SUFFIXES
            and p.resolve().parent == source_dir.resolve()
        )
        if len(sources) != 1:
            raise HTTPException(status_code=404, detail="The session has no available retained audio.")
        try:
            analysis = realign_grid(prior["audio_analysis"], request.delta_ms)
            choreo = _compose_job(analysis, _get_catalogue(), recipe)
        except (ValueError, NoMatchingPhrasesError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        new_id = uuid.uuid4().hex[:12]
        out = out_dir / new_id
        if (out_dir / f"{new_id}.json").exists() or (out_dir / f"{new_id}{SUMMARY_SUFFIX}").exists():
            raise HTTPException(status_code=409, detail="Please retry to allocate a new job ID.")
        try:
            out.mkdir(exist_ok=False)
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail="Please retry to allocate a new job ID.") from exc
        try:
            source = sources[0]
            dest = out / source.name
            try:
                os.link(source, dest)
            except OSError:
                shutil.copyfile(source, dest)
            _persist_generated_job(out_dir, new_id, {
                "job_id": new_id, "audio_analysis": analysis, "generation_recipe": recipe,
                "grid_realignment": {"parent_job_id": job_id, "delta_ms": request.delta_ms}, **choreo,
            })
        except Exception as exc:
            shutil.rmtree(out, ignore_errors=True)
            logger.exception("Could not save manually realigned job %s", new_id)
            raise HTTPException(status_code=500, detail="The previous session is unchanged; the adjusted copy could not be saved.") from exc
        return {"job_id": new_id}

    @app.get("/api/reference-model")
    def reference_model_info() -> dict[str, Any]:
        """Describe the optional FBX-derived atlas and auto-rigged sculpt."""
        return _reference_info()

    @app.get("/api/reference-model/atlas", include_in_schema=False)
    def reference_model_atlas() -> FileResponse:
        if not reference_atlas_path.is_file():
            raise HTTPException(status_code=404, detail="No static sculpt atlas available")
        return FileResponse(reference_atlas_path, media_type="image/png", filename=reference_atlas_path.name)

    @app.get("/api/reference-model/glb", include_in_schema=False)
    def reference_model_glb() -> FileResponse:
        if not reference_glb_path.is_file() or not reference_rig_manifest_path.is_file():
            raise HTTPException(status_code=404, detail="No auto-rigged sculpt available")
        return FileResponse(
            reference_glb_path,
            media_type="model/gltf-binary",
            filename=reference_glb_path.name,
        )

    @app.get("/api/demo-info")
    def demo_info() -> dict[str, Any]:
        """Describe the optional bundled demo audio excerpt."""
        return {
            "available": demo_audio_path.is_file(),
            "filename": demo_audio_path.name if demo_audio_path.is_file() else None,
            "stem": demo_audio_path.stem if demo_audio_path.is_file() else None,
            "description": "Short excerpt from the local adavu dataset, for trying the studio without an upload.",
        }

    @app.get("/api/demo-audio", include_in_schema=False)
    def demo_audio() -> FileResponse:
        if not demo_audio_path.is_file():
            raise HTTPException(status_code=404, detail="No bundled demo audio available")
        return FileResponse(demo_audio_path, media_type="audio/mpeg", filename=demo_audio_path.name)

    @app.get("/api/jobs")
    def list_jobs(limit: int = Query(20, ge=1, le=100)) -> list[dict[str, Any]]:
        """List previously generated choreography jobs, newest first."""
        if not out_dir.is_dir():
            return []
        job_files = [
            p for p in out_dir.glob("*.json") if not p.name.endswith(SUMMARY_SUFFIX)
        ]
        recent = sorted(job_files, key=lambda p: p.stat().st_mtime, reverse=True)
        jobs: list[dict[str, Any]] = []
        for job_file in recent[:limit]:
            summary = _load_job_summary(job_file)
            if summary is None:
                continue
            jobs.append({**summary, "source_available": _has_source(out_dir, job_file.stem)})
        return jobs

    @app.get("/api/model-info")
    def model_info() -> dict[str, Any]:
        """Describe the locally trained mudra and recorded-join priors."""
        return _model_info()

    @app.post("/api/choreography/{job_id}/render")
    def render_choreography_job(
        job_id: str,
        max_seconds: float = Query(0.0, ge=0, le=600),
        width: int = Query(960, ge=160, le=1920),
        height: int = Query(540, ge=90, le=1080),
    ) -> dict[str, Any]:
        """Render a saved job into an MP4 animation muxed with its source audio.

        max_seconds <= 0 renders the full available duration.
        """
        _validate_job_id(job_id)
        job_file = out_dir / f"{job_id}.json"
        if not job_file.is_file():
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        sources = sorted((out_dir / job_id).glob("source.*"))
        if not sources:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' has no retained source media")
        job = json.loads(job_file.read_text(encoding="utf-8"))
        video_path = out_dir / job_id / "preview.mp4"
        beats = (job.get("audio_analysis") or {}).get("beats")
        with _render_lock:
            render_choreography_video(
                job,
                sources[0],
                video_path,
                beats=beats,
                width=width,
                height=height,
                max_seconds=max_seconds,
            )
        job_duration = job.get("duration_s")
        limit = float(job_duration) if max_seconds <= 0 and job_duration is not None else float(max_seconds)
        duration = limit if job_duration is None else min(limit, float(job_duration))
        return {
            "job_id": job_id,
            "video_url": f"/api/media/{job_id}/preview.mp4",
            "duration_s": round(duration, 2),
        }

    @app.get("/api/media/{job_id}/source", include_in_schema=False)
    def get_source_media(job_id: str) -> FileResponse:
        _validate_job_id(job_id)
        sources = sorted((out_dir / job_id).glob("source.*"))
        if not sources:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' has no retained source media")
        media_type = mimetypes.guess_type(sources[0].name)[0] or "application/octet-stream"
        return FileResponse(sources[0], media_type=media_type, filename=sources[0].name)

    @app.get("/api/media/{job_id}/preview.mp4", include_in_schema=False)
    def get_preview_video(job_id: str) -> FileResponse:
        _validate_job_id(job_id)
        video_path = out_dir / job_id / "preview.mp4"
        if not video_path.is_file():
            raise HTTPException(status_code=404, detail=f"No preview for job '{job_id}'")
        return FileResponse(video_path, media_type="video/mp4", filename=f"nritya-{job_id}.mp4")

    # Static frontend is registered last so API routes always take precedence.
    if (dist_dir / "index.html").is_file():
        # Production build from Vite. Hashed assets and self-hosted media are
        # mounted explicitly; every other non-API path falls back to the SPA so
        # deep links such as /studio and /library survive a refresh.
        dist_assets = dist_dir / "assets"
        if dist_assets.is_dir():
            app.mount("/assets", StaticFiles(directory=str(dist_assets)), name="assets")
        for media_name in ("photos", "fonts", "models", "brand"):
            media_dir = dist_dir / media_name
            if media_dir.is_dir():
                app.mount(
                    f"/{media_name}",
                    StaticFiles(directory=str(media_dir)),
                    name=media_name,
                )

        @app.get("/", include_in_schema=False)
        def frontend_index() -> FileResponse:
            return FileResponse(dist_dir / "index.html")

        @app.get("/{full_path:path}", include_in_schema=False)
        def frontend_spa(full_path: str) -> FileResponse:
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not Found")
            base = dist_dir.resolve()
            candidate = (base / full_path).resolve()
            if candidate.is_file() and base in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(dist_dir / "index.html")

    elif (frontend_dir / "index.html").is_file():
        # Legacy single-page static frontend retained for existing tests and
        # installations that have not built the Vite application yet.

        @app.get("/", include_in_schema=False)
        def frontend_index() -> FileResponse:
            return FileResponse(frontend_dir / "index.html")

        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
    else:

        @app.get("/", include_in_schema=False)
        def frontend_missing() -> dict[str, str]:
            return {"message": "Frontend not installed; API is available at /api/health and /docs."}

    return app


_app_instance: FastAPI | None = None


def get_app() -> FastAPI:
    """Return the process-wide application, creating it on first use."""
    global _app_instance
    if _app_instance is None:
        _app_instance = create_app()
    return _app_instance


def __getattr__(name: str) -> Any:
    # Lazy `app` attribute so importing this module has no side effects; uvicorn
    # still resolves `app.main:app` through this hook.
    if name == "app":
        return get_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
