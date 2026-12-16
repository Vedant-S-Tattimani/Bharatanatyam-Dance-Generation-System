from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.audio.realign import realign_grid  # noqa: E402


def test_grid_nudge_preserves_audio_onsets_and_reports_shifted_section_indices():
    analysis = {
        "duration_s": 2.0, "offset_ms": 20, "tala_beats": 8,
        "beats": [
            {"time_s": .08, "index": 0, "is_sam": False},
            {"time_s": .58, "index": 1, "is_sam": True},
            {"time_s": 1.08, "index": 2, "is_sam": False},
            {"time_s": 1.58, "index": 3, "is_sam": False},
        ],
        "musical_patterns": {
            "section_changes": [{"time_s": 1.08, "beat_index": 2}],
            "cadence_windows": [{"time_s": .58, "start_beat_index": 0, "sam_beat_index": 1}],
            "cadence_count": 1,
        },
        "perc_onsets_s": [.08, .59, 1.12],
        "verified_beats_s": [.08, .58, 1.08],
    }
    fixed = realign_grid(analysis, -100)
    assert fixed["offset_ms"] == -80
    assert [b["time_s"] for b in fixed["beats"]] == [.48, .98, 1.48]
    assert fixed["first_sam_index"] == 0
    assert fixed["musical_patterns"]["section_changes"] == [{"time_s": .98, "beat_index": 1}]
    assert fixed["musical_patterns"]["cadence_count"] == 0
    assert fixed["perc_onsets_s"] == analysis["perc_onsets_s"]
    assert "verified_beats_s" not in fixed
    assert analysis["beats"][0]["time_s"] == .08
