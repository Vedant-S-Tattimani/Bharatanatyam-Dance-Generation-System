"""Integration and unit tests for Steps 3-5: Catalogue, Planner, Renderer, and FastAPI endpoints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.audio.analyzer import SR, analyze_audio, section_changes  # noqa: E402
from app.catalogue.builder import build_catalogue, extract_clean_segments  # noqa: E402
from app import main as app_main  # noqa: E402
from app.main import create_app  # noqa: E402
from app.motion.preview import render_choreography_video  # noqa: E402
from app.planner.choreographer import (  # noqa: E402
    NoMatchingPhrasesError, _blend_boundary_symmetric, _join_cost, _rhythm_match,
    _window_rhythm, plan_choreography,
)


def test_equal_tempo_phrase_rank_reacts_to_percussion_texture_and_accent() -> None:
    beats = [0., .5, 1., 1.5, 2.]
    sparse = _window_rhythm(beats, np.asarray([0., .5, 1., 1.5]), np.asarray([0.]))
    busy = _window_rhythm(beats, np.arange(0., 2., .19), np.asarray([0., .5, 1.]))
    assert sparse is not None and busy is not None
    assert sparse["texture"] == "steady"
    assert busy["texture"] == "busy"
    lo = np.asarray([0., 1.])
    hi = np.asarray([0., .5, 1.])
    assert _rhythm_match(sparse, lo)[0] < _rhythm_match(sparse, hi)[0]
    assert _rhythm_match(busy, hi)[0] < _rhythm_match(busy, lo)[0]
    aligned, evidence = _rhythm_match(busy, hi)
    assert evidence and evidence["matched_accents"] == 3
    assert aligned < _rhythm_match(busy, hi + .19)[0]
    assert _window_rhythm(beats, np.asarray([.2]), np.asarray([])) is None
    assert _rhythm_match(None, hi) == (0., None)


def test_join_penalizes_the_identical_excerpt_even_after_the_recency_window() -> None:
    original = {"unit": {"unit_id": "take-a/phrase-1", "source_stem": "take-a", "adavu": "Nattadavu"}, "mudra_labels": []}
    alternate = {"unit": {"unit_id": "take-a/phrase-2", "source_stem": "take-a", "adavu": "Nattadavu"}, "mudra_labels": []}
    intervening = {"unit": {"unit_id": "other/phrase-1", "source_stem": "other", "adavu": "ParavalAdavu"}, "mudra_labels": []}
    older = [original] + [intervening] * 6
    cost = _join_cost(older, original, None, None, 0.0, 0.0)
    alternate_cost = _join_cost(older, alternate, None, None, 0.0, 0.0)
    assert cost["reused_excerpt"] > 2.0
    assert alternate_cost["reused_excerpt"] == 0.0
    assert _join_cost([original] * 9, original, None, None, 0.0, 0.0)["reused_excerpt"] == 4.2


def test_vertical_join_eases_discontinuity_without_creating_or_moving_contact() -> None:
    frames = [
        {
            "pose_world": [[0., 0., 0.]] * 33, "travel_x": 0.0,
            "jump_y": .01 if i < 5 else .21,
            "foot_l_y": .02 if i < 5 else .42,
            "foot_r_y": .30 if i < 5 else .22,
            "left_hand_rel": None, "face_expr": None,
        }
        for i in range(10)
    ]
    _blend_boundary_symmetric(frames, 5, half_win=3)
    assert 0.0 < abs(frames[5]["jump_y"] - frames[4]["jump_y"]) < .08
    assert 0.085 < frames[5]["foot_l_y"] < .35
    assert all(p["foot_l_y"] == .02 for p in frames[:5])
    assert all(p["foot_l_y"] > .085 for p in frames[5:])
    assert (frames[0]["jump_y"], frames[-1]["jump_y"]) == (.01, .21)
    assert all(f["left_hand_rel"] is None and f["face_expr"] is None for f in frames)


def _make_synthetic_project(tmp_path: Path) -> Path:
    """Create minimal synthetic inventory, motion, and audio fixtures on disk."""
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "data" / "motion").mkdir(parents=True)
    (tmp_path / "data" / "audio").mkdir(parents=True)

    fps = 30.0
    n_frames = 180  # 6 seconds
    beat_times = [round(i * 0.5, 4) for i in range(12)]

    def _make_pose_frames(pose_shift: float, keep_hands: bool = True, break_mid: bool = False) -> list[dict]:
        frames = []
        for f in range(n_frames):
            valid = not (break_mid and 80 <= f <= 95)
            pw = np.zeros((33, 3), dtype=float)
            pw[:, 0] = np.linspace(-0.2, 0.2, 33) + pose_shift
            pw[:, 1] = np.linspace(-0.5, 0.5, 33) + 0.05 * np.sin(f * 0.2)
            hand = np.zeros((21, 3), dtype=float).tolist() if (keep_hands and f % 3 != 0) else None
            frames.append({
                "f": f,
                "t": round(f / fps, 4),
                "valid": valid,
                "interpolated": False,
                "travel_x": round(0.1 * np.sin(f * 0.05), 4),
                "jump_y": 0.01,
                "foot_l_y": 0.02,
                "foot_r_y": 0.02,
                "pose_world": np.round(pw, 4).tolist() if valid else None,
                "pose_img": None,
                "left_hand_img": None,
                "right_hand_img": None,
                "left_hand_rel": hand if valid else None,
                "right_hand_rel": hand if valid else None,
            })
        return frames

    clips_inv = [
        {"filename": "Nattadavu1.mp4", "adavu_canonical": "Nattadavu", "adavu_alternates": [], "broken": False},
        {"filename": "ThaiyaThaihi1.mp4", "adavu_canonical": "ThaiyaThaihiAdavu", "adavu_alternates": [], "broken": False},
        {"filename": "ThaThaiTham1.mp4", "adavu_canonical": "ThaThaiThamAdavu", "adavu_alternates": ["KorvaiAdavu"], "broken": False},
        {"filename": "KorvaiAdavu1.mp4", "adavu_canonical": "ThaThaiThamAdavu", "adavu_alternates": ["KorvaiAdavu"], "broken": False},
        {"filename": "KudithuMettuAdavu3.mp4", "adavu_canonical": "KudithuMettuAdavu", "adavu_alternates": [], "broken": False},
    ]
    (tmp_path / "docs" / "inventory_report.json").write_text(json.dumps({"clips": clips_inv}), encoding="utf-8")
    (tmp_path / "frontend" / "assets").mkdir(parents=True)
    (tmp_path / "frontend" / "index.html").write_text("<html>Nritya</html>", encoding="utf-8")
    (tmp_path / "frontend" / "assets" / "app.js").write_text("window.ok = true;", encoding="utf-8")
    (tmp_path / "data" / "samples").mkdir(parents=True)
    (tmp_path / "data" / "samples" / "demo.mp3").write_bytes(b"demo-fixture")

    specs = [
        ("Nattadavu1", 0.0, True, False, 0.04),
        ("ThaiyaThaihi1", 0.04, True, False, 0.04),
        ("ThaThaiTham1", 0.08, True, False, 0.05),
        ("KorvaiAdavu1", 0.0, True, False, 0.04),  # Excluded as unconfirmed Korvai alias
        ("KudithuMettuAdavu3", 0.0, False, False, 0.05),  # Excluded: 0% hands
    ]
    for stem, shift, hands, brk, cv in specs:
        motion = {
            "fps": fps,
            "n_frames": n_frames,
            "duration_s": 6.0,
            "depth_travel_reliability": {"torso_scale_cv": cv},
            "foot_strikes": [
                {"frame": f_st, "time_s": round(f_st / fps, 4), "side": "left" if k % 2 == 0 else "right"}
                for k, f_st in enumerate(range(15, n_frames, 30))
            ],
            "frames": _make_pose_frames(shift, keep_hands=hands, break_mid=brk),
        }
        (tmp_path / "data" / "motion" / f"{stem}.json").write_text(json.dumps(motion), encoding="utf-8")
        analysis = {
            "bpm_median": 120.0,
            "tala": "Adi",
            "tala_beats": 8,
            "beats": [{"time_s": t, "tala_pos": (i % 8) + 1, "is_sam": (i % 8 == 0)} for i, t in enumerate(beat_times)],
        }
        (tmp_path / "data" / "audio" / f"{stem}_analysis.json").write_text(json.dumps(analysis), encoding="utf-8")

    return tmp_path


@pytest.mark.parametrize(("options", "message"), [
    ({"tala": "unknown"}, "Unsupported tala"),
    ({"allowed_adavus": "Nattadavu"}, "No matching phrase"),
    ({"offset_ms": "10000"}, "two beats"),
])
def test_generation_rejects_unusable_settings(tmp_path: Path, options: dict[str, str], message: str):
    proj = _make_synthetic_project(tmp_path)
    build_catalogue(proj, target_phrase_beats=4, workers=1)
    client = TestClient(create_app(root=proj))
    wav = tmp_path / "Nattadavu1.wav"
    samples = np.zeros(6 * SR, dtype=np.float32)
    samples[SR // 2::SR // 2] = 1
    sf.write(wav, samples, SR)
    response = client.post(
        "/api/choreography/generate",
        files={"file": (wav.name, wav.read_bytes(), "audio/wav")},
        data={"use_demucs": "false", **options},
    )
    assert response.status_code == 422
    assert message in response.json()["detail"]
    assert not list((proj / "data" / "output").glob("*"))
    assert not list((proj / "data" / ".tmp").glob("*"))


def test_sections_drive_executable_plan(tmp_path: Path):
    project = _make_synthetic_project(tmp_path)
    catalogue = build_catalogue(project, target_phrase_beats=8, workers=1)
    energy = [0.1] * 5 + [0.7] * 9
    assert not section_changes([0.1] * 5 + [1.] + [0.1] * 8, [1.] * 14)
    assert list(section_changes([0.1] * 14, [1.] * 5 + [4.] * 9)) == [5]
    changes = section_changes(energy, [1.] * 14)
    assert list(changes) == [5]
    beats = [dict(time_s=i / 2, energy=e, is_sam=i % 8 == 0,
                  is_section_start=i in changes) for i, e in enumerate(energy)]
    analysis = dict(beats=beats, bpm_median=120, tala_beats=8)
    result = plan_choreography(analysis, catalogue, root=project)
    plan = result["phrase_plan"]
    assert result["sequence_search"]["cost"] == pytest.approx(sum(p["total_cost"] for p in plan))
    assert result["sequence_search"]["full_units"] == sum(not p["cropped"] for p in plan)
    assert [p["song_beat_start_idx"] for p in plan if p["section_start"]] == [5]
    assert plan[0]["target_energy"] < plan[1]["target_energy"]
    assert plan[0]["cropped"]
    assert plan[1]["cost_terms"]["pose"] == 0
    assert plan[-1]["song_beat_end_idx"] == 13
    for a, b in zip(plan, plan[1:]):
        assert a["target_beats_s"][-1] == b["target_beats_s"][0]
    for p in plan:
        assert sum(p["cost_terms"].values()) == pytest.approx(p["total_cost"])
        assert len(p["src_beats_s"]) == len(p["target_beats_s"])
    assert len(plan) == result["phrase_count"]


def test_corrupt_upload_and_missing_motion(tmp_path: Path):
    project = _make_synthetic_project(tmp_path)
    catalogue = build_catalogue(project, target_phrase_beats=4, workers=1)
    client = TestClient(create_app(root=project))
    response = client.post("/api/choreography/generate", files={"file": ("broken.wav", b"broken")},
                           data={"use_demucs": "false"})
    assert response.status_code == 422
    assert "decode" in response.json()["detail"]
    for unit in catalogue["units"]:
        unit["motion_path"] = "missing.json"
    with pytest.raises(NoMatchingPhrasesError, match="Cannot render"):
        plan_choreography({"beats": [{"time_s": 0}, {"time_s": 0.5}]}, catalogue, root=project)


def test_extract_clean_segments_splits_gaps_and_checks_hands():
    frames = []
    for i in range(150):  # 5s @ 30fps
        valid = not (60 <= i <= 75)
        has_hand = i < 60
        frames.append({
            "f": i,
            "valid": valid,
            "left_hand_rel": [[0.0, 0.0, 0.0]] * 21 if has_hand else None,
            "right_hand_rel": [[0.0, 0.0, 0.0]] * 21 if has_hand else None,
        })
    segs = extract_clean_segments(frames, fps=30.0, min_segment_s=2.0, min_hand_ratio=0.50)
    assert len(segs) == 1
    assert segs[0]["start_frame"] == 0 and segs[0]["end_frame"] == 59


def test_catalogue_planner_api_and_render_end_to_end(tmp_path: Path):
    proj = _make_synthetic_project(tmp_path)
    cat = build_catalogue(proj, target_phrase_beats=4, workers=1)

    assert "KorvaiAdavu1.mp4" in cat["excluded_unconfirmed_aliases"]
    assert cat["confirmed_units"] > 0 and cat["unconfirmed_units"] > 0
    assert cat["per_adavu_summary"]["ThaThaiThamAdavu"]["confirmed"] is False
    assert all(u["source_stem"] != "KudithuMettuAdavu3" for u in cat["units"])

    # Synthetic 120 BPM WAV
    wav = tmp_path / "Nattadavu1.wav"
    sr = SR
    dur = 9.0
    t_arr = np.zeros(int(dur * sr), dtype=np.float32)
    for b_t in np.arange(0.5, dur - 0.2, 0.5):
        s = int(b_t * sr)
        tt = np.arange(int(0.03 * sr)) / sr
        t_arr[s : s + len(tt)] += 0.8 * np.sin(2 * np.pi * 440.0 * tt) * np.exp(-tt * 60.0)
    sf.write(str(wav), t_arr, sr)

    analysis, _, _ = analyze_audio(wav, tala_name="adi", use_demucs=False)
    assert len(analysis["energy_curve"]) == 32
    assert analysis["affect"]["label"] in {"calm", "flowing", "bright", "driving"}
    assert analysis["affect"]["basis"].startswith("heuristic")

    # 1. Test include_unconfirmed=False & exclude_stems={"Nattadavu1"}
    choreo_conf = plan_choreography(
        analysis, cat, root=proj, fps=30.0, include_unconfirmed=False, exclude_stems={"Nattadavu1"}
    )
    assert "ThaThaiThamAdavu" not in choreo_conf["adavus_used"]
    assert "Nattadavu1" not in choreo_conf["source_stems_used"]
    assert choreo_conf["frame_quantization_check_ms"]["median_ms"] <= 25.0
    assert choreo_conf["frame_quantization_check_ms"]["max_ms"] <= 60.0
    assert choreo_conf["planned_foot_strikes_vs_beats"]["strike_count"] > 0
    assert choreo_conf["transition_metrics"]["foot_sliding"]["count"] >= 0
    assert len(choreo_conf["affect_timeline"]) == choreo_conf["phrase_count"]
    # Strict constant-FPS spacing
    dts = [round(choreo_conf["frames"][i + 1]["t"] - choreo_conf["frames"][i]["t"], 4) for i in range(len(choreo_conf["frames"]) - 1)]
    assert all(abs(dt - 1.0 / 30.0) < 0.002 for dt in dts)
    assert abs(choreo_conf["duration_s"] - (choreo_conf["n_frames"] - 1) / 30.0) <= 0.002
    assert any(fr["left_hand_rel"] is None for fr in choreo_conf["frames"])
    assert choreo_conf["mudra_planning"]["enabled"] is False
    assert choreo_conf["transition_planning"]["enabled"] is False
    assert choreo_conf["transition_planning"]["basis"] == "disabled"
    assert all(ev["transition_score"] is None for ev in choreo_conf["timeline_events"])

    # 1b. A supplied mudra prior is reported without changing frame timing or hand data.
    mudra_annotations = {
        u["unit_id"]: {
            "labels": ["TestMudra"],
            "left": {"confidence": 0.9},
            "right": {"confidence": 0.9},
        }
        for u in cat["units"]
    }
    choreo_mudra = plan_choreography(
        analysis,
        cat,
        root=proj,
        fps=30.0,
        include_unconfirmed=False,
        exclude_stems={"Nattadavu1"},
        mudra_annotations=mudra_annotations,
        mudra_weight=2.0,
    )
    assert choreo_mudra["mudra_planning"]["enabled"] is True
    assert choreo_mudra["mudra_planning"]["annotated_units"] == len(mudra_annotations)
    assert all(ev["mudra_labels"] == ["TestMudra"] for ev in choreo_mudra["timeline_events"])
    assert len(choreo_mudra["frames"]) == len(choreo_conf["frames"])

    # 2. Test include_unconfirmed=True enables ThaThaiThamAdavu
    choreo_unconf = plan_choreography(
        analysis, cat, root=proj, fps=30.0, include_unconfirmed=True, exclude_stems={"Nattadavu1"}
    )
    assert choreo_unconf["include_unconfirmed"] is True

    # 3. Render choreography MP4 with audio
    out_mp4 = tmp_path / "rendered_dance.mp4"
    render_choreography_video(choreo_conf, wav, out_mp4, beats=analysis["beats"], width=320, height=180)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0

    # 4. Test FastAPI endpoints (auto-excludes uploaded Nattadavu1.wav stem!)
    app = create_app(root=proj)
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["catalogue"]["total_units"] == cat["total_units"]

    r_cat = client.get("/api/catalogue?include_unconfirmed=false")
    assert r_cat.status_code == 200
    assert r_cat.json()["total_units"] == cat["confirmed_units"]

    with wav.open("rb") as fh:
        r_gen = client.post(
            "/api/choreography/generate",
            files={"file": ("recordings/Nattadavu1.wav", fh, "audio/wav")},
            data={"tala": "adi", "use_demucs": "false", "fps": "30", "include_unconfirmed": "false"},
        )
    assert r_gen.status_code == 200
    body = r_gen.json()
    assert "Nattadavu1" not in body["source_stems_used"]
    assert "ThaThaiThamAdavu" not in body["adavus_used"]
    assert body["frame_quantization_check_ms"]["median_ms"] <= 25.0
    assert body["mudra_planning"]["enabled"] is False
    assert body["transition_planning"]["enabled"] is False

    r_get = client.get(f"/api/choreography/{body['job_id']}")
    assert r_get.status_code == 200
    assert r_get.json()["audio_analysis"]["affect"]["label"] in {"calm", "flowing", "bright", "driving"}
    assert r_get.json()["source_available"] is True
    assert client.get("/api/choreography/..bad").status_code == 400

    # 5. Website, demo, jobs, retained media, and export endpoints
    assert r_health.json()["frontend_available"] is True
    assert "<html>" in client.get("/").text
    assert "window.ok" in client.get("/assets/app.js").text
    r_demo_info = client.get("/api/demo-info")
    assert r_demo_info.status_code == 200 and r_demo_info.json()["available"] is True
    assert client.get("/api/demo-audio").content == b"demo-fixture"
    jobs_summary = client.get("/api/jobs").json()
    assert r_get.json()["audio_analysis"]["source_file"] == wav.name
    assert jobs_summary[0]["source_file"] == wav.name
    job_ids = [j["job_id"] for j in jobs_summary]
    assert body["job_id"] in job_ids
    assert next(j for j in jobs_summary if j["job_id"] == body["job_id"])["source_available"] is True
    assert client.get(f"/api/media/{body['job_id']}/source").status_code == 200

    orphan = proj / "data" / "output" / "orphan123.json"
    orphan.write_text(json.dumps({"job_id": "orphan123", "song_bpm": 90.0}), encoding="utf-8")
    assert client.get("/api/choreography/orphan123").json()["source_available"] is False
    assert next(j for j in client.get("/api/jobs").json() if j["job_id"] == "orphan123")["source_available"] is False
    r_render = client.post(
        f"/api/choreography/{body['job_id']}/render?max_seconds=2&width=160&height=90"
    )
    assert r_render.status_code == 200
    assert r_render.json()["video_url"] == f"/api/media/{body['job_id']}/preview.mp4"
    r_preview = client.get(r_render.json()["video_url"])
    assert r_preview.status_code == 200 and len(r_preview.content) > 0


def test_model_info_endpoint_without_local_artifacts(tmp_path: Path):
    proj = _make_synthetic_project(tmp_path)
    client = TestClient(create_app(root=proj))

    info = client.get("/api/model-info")
    assert info.status_code == 200
    body = info.json()
    assert body["available"] is False
    assert body["version"] is None
    assert body["annotations"]["available"] is False
    assert body["annotations"]["unit_count"] == 0
    assert body["transition_prior"]["available"] is False
    assert body["transition_prior"]["summaries_available"] is False

    ann_path = proj / "data" / "catalogue" / "mudra_annotations.json"
    ann_path.parent.mkdir(parents=True, exist_ok=True)
    ann_path.write_text(
        json.dumps({"units": {"u1": {"labels": ["Sikharam"]}}}),
        encoding="utf-8",
    )
    body = client.get("/api/model-info").json()
    assert body["annotations"]["available"] is True
    assert body["annotations"]["unit_count"] == 1
    assert body["annotations"]["label_count"] == 1

    health = client.get("/api/health").json()
    assert health["mudra_model"]["available"] is False
    assert health["mudra_model"]["annotations"]["unit_count"] == 1
    assert health["transition_prior"]["available"] is False

    # The FBX-derived reference is optional and never required for generation.
    reference = client.get("/api/reference-model")
    assert reference.status_code == 200
    assert reference.json()["available"] is False
    assert reference.json()["atlas_url"] is None
    assert reference.json()["rigged"] is False
    assert client.get("/api/reference-model/atlas").status_code == 404
    assert client.get("/api/reference-model/glb").status_code == 404
    assert health["reference_model"]["available"] is False

    atlas_path = (
        proj / "data" / "imported_models" / "bharathanatyam-dancer" / "derived"
        / "bharatanatyam_turntable_atlas_4x4_512.png"
    )
    atlas_path.parent.mkdir(parents=True, exist_ok=True)
    atlas_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    (atlas_path.parent / "bharatanatyam_turntable_manifest.json").write_text(
        json.dumps({"frame_count": 16, "grid": {"columns": 4, "rows": 4}, "tile_size": 512}),
        encoding="utf-8",
    )
    reference = client.get("/api/reference-model").json()
    assert reference["available"] is True
    assert reference["atlas_url"] == "/api/reference-model/atlas"
    assert reference["frame_count"] == 16
    assert reference["grid"] == {"columns": 4, "rows": 4}
    assert client.get("/api/reference-model/atlas").content == b"\x89PNG\r\n\x1a\n"

    rig_path = atlas_path.parent / "bharatanatyam_dancer_rigged.glb"
    rig_path.write_bytes(b"glTF")
    (atlas_path.parent / "bharatanatyam_rig_manifest.json").write_text(
        json.dumps(
            {
                "version": "nritya-fbx-autorig-v1",
                "bone_names": ["hips", "spine"],
                "bone_targets": {"hips": {"from": "hip_center", "to": "chest"}},
                "rest_direction": {"hips": [0.0, 1.0, 0.0]},
                "rest_positions": {"hips": {"head": [0.0, 0.0, 0.0]}},
                "joint_indices": {"left_hip": 23},
            }
        ),
        encoding="utf-8",
    )
    reference = client.get("/api/reference-model").json()
    assert reference["rigged"] is True
    assert reference["rig"]["glb_url"] == "/api/reference-model/glb"
    assert reference["rig"]["manifest"]["bone_names"] == ["hips", "spine"]
    assert client.get("/api/reference-model/glb").content == b"glTF"
    health = client.get("/api/health").json()["reference_model"]
    assert health["available"] is True
    assert health["rigged"] is True


def test_planner_aligns_native_multi_tala_cycles_and_cadences(tmp_path: Path):
    proj = _make_synthetic_project(tmp_path)
    cat = build_catalogue(proj, target_phrase_beats=8, workers=1, out_path=proj / "data" / "catalogue" / "catalogue.json")

    # 6-beat Rupaka tala: phrases must align natively to every 6-beat Sam boundary (0, 6, 12)
    rupaka_beats = [
        {
            "index": i,
            "time_s": round(i * 0.5, 4),
            "tala_pos": (i % 6) + 1,
            "is_sam": (i % 6 == 0),
            "is_cadence_end": (i == 12),
            "local_bpm": 120.0,
            "energy": 0.9 if i == 12 else 0.5,
        }
        for i in range(13)
    ]
    analysis_6 = {
        "tala": "Rupaka",
        "tala_beats": 6,
        "bpm_median": 120.0,
        "duration_s": 6.0,
        "separation_backend": "hpss_fallback",
        "nadai": {"gati": "tisra", "subdivision": 3, "confidence": 0.8},
        "energy_curve": [0.5] * 32,
        "affect": {"label": "flowing", "intensity_score": 0.5},
        "beats": rupaka_beats,
    }
    plan = plan_choreography(analysis_6, cat, proj, fps=30.0)
    assert plan["tala_beats"] == 6
    assert plan["nadai"]["gati"] == "tisra"
    assert plan["sam_aligned_phrases"] >= 2
    assert plan["cadence_hits"] >= 1
    starts = [ev["song_beat_index"] for ev in plan["timeline_events"] if ev["is_phrase_start"]]
    assert starts == [0, 6]



@pytest.mark.parametrize("fail_summary", [True, False], ids=["summary-write", "job-write"])
def test_generation_rolls_back_a_failed_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_summary: bool,
) -> None:
    project = _make_synthetic_project(tmp_path / "project")
    build_catalogue(project, target_phrase_beats=4, workers=1)
    outputs = project / "test-output"
    outputs.mkdir()
    retained = outputs / "prior.json"
    retained.write_text('{"job_id":"prior","phrase_count":3}', encoding="utf-8")
    client = TestClient(create_app(root=project, output_dir=outputs))

    def fake_analysis(*args, **kwargs):
        return {"source_file": "temporary.wav"}, None, None

    def fake_plan(*args, **kwargs):
        return {
            "song_bpm": 120, "tala": "adi", "separation_backend": "fixture",
            "beat_source": "fixture", "include_unconfirmed": False, "excluded_stems": [],
            "fps": 30, "duration_s": 1, "n_frames": 2, "phrase_count": 1,
            "phrase_plan": [], "sequence_search": {}, "adavus_used": [], "source_stems_used": [],
            "frame_quantization_check_ms": {}, "planned_foot_strikes_vs_beats": {},
            "transition_metrics": {}, "mudra_planning": {}, "transition_planning": {},
            "timeline_events": [], "frames": [],
        }

    write_json = app_main._write_json_atomic

    def failed_disk_write(path: Path, data: dict) -> None:
        if path.name.endswith(app_main.SUMMARY_SUFFIX) == fail_summary:
            path.with_name(path.name + ".tmp").write_text("incomplete", encoding="utf-8")
            raise OSError("test storage failure")
        write_json(path, data)

    monkeypatch.setattr(app_main, "analyze_audio", fake_analysis)
    monkeypatch.setattr(app_main, "plan_choreography", fake_plan)
    monkeypatch.setattr(app_main, "_write_json_atomic", failed_disk_write)
    response = client.post("/api/choreography/generate", files={"file": ("test.wav", b"fixture")})

    assert response.status_code == 500
    assert list(outputs.iterdir()) == [retained]
    assert retained.read_text(encoding="utf-8") == '{"job_id":"prior","phrase_count":3}'
    assert [job["job_id"] for job in client.get("/api/jobs").json()] == ["prior"]
    assert not any((project / "data" / ".tmp").iterdir())



def test_realignment_saves_new_session_without_reanalyzing_or_changing_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _make_synthetic_project(tmp_path)
    catalogue = build_catalogue(project)
    assert catalogue["units"]
    calls = []

    def fake_analyze(path, **_settings):
        calls.append(path)
        beats = [
            {"index": i, "time_s": .12 + .5 * i, "is_sam": i % 8 == 0, "tala_pos": i % 8 + 1}
            for i in range(12)
        ]
        return {
            "bpm_median": 120., "tala": "Adi", "tala_beats": 8, "duration_s": 6.,
            "beats": beats, "beat_count": len(beats), "first_sam_index": 0,
            "offset_ms": 0., "perc_onsets_s": [.12, .63, 1.13, 1.62, 2.11, 2.62],
        }, np.zeros(2), 22050

    monkeypatch.setattr(app_main, "analyze_audio", fake_analyze)
    client = TestClient(create_app(root=project))
    retained = b"audio bytes retained during this isolated fixture"
    initial = client.post(
        "/api/choreography/generate",
        files={"file": ("controlled.wav", retained, "audio/wav")},
        data={"tala": "adi", "allowed_adavus": "Nattadavu,ThaiyaThaihiAdavu", "seed": 15, "use_demucs": False},
    )
    assert initial.status_code == 200, initial.text
    original_id = initial.json()["job_id"]
    original = client.get(f"/api/choreography/{original_id}").json()
    assert client.post(f"/api/choreography/{original_id}/realign", json={"delta_ms": 251}).status_code == 422
    shifted = client.post(f"/api/choreography/{original_id}/realign", json={"delta_ms": 50})
    assert shifted.status_code == 200, shifted.text
    changed_id = shifted.json()["job_id"]
    assert changed_id != original_id and len(calls) == 1
    changed = client.get(f"/api/choreography/{changed_id}").json()
    assert changed["audio_analysis"]["beats"][0]["time_s"] == .17
    assert changed["audio_analysis"]["offset_ms"] == 50
    assert changed["audio_analysis"]["perc_onsets_s"] == original["audio_analysis"]["perc_onsets_s"]
    assert changed["generation_recipe"] == original["generation_recipe"]
    assert changed["grid_realignment"] == {"parent_job_id": original_id, "delta_ms": 50}
    assert changed["beat_source"] == "unverified"
    assert client.get(f"/api/choreography/{original_id}").json() == original
    assert client.get(f"/api/media/{original_id}/source").content == retained
    assert client.get(f"/api/media/{changed_id}/source").content == retained
