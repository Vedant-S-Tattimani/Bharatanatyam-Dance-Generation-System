"""Bounded manual correction of an estimated beat grid, without altering audio."""
from __future__ import annotations

import math
from typing import Any


def realign_grid(audio: dict[str, Any], nudge_ms: int) -> dict[str, Any]:
    if not -250 <= nudge_ms <= 250 or nudge_ms == 0:
        raise ValueError("Choose a nonzero beat offset between -250 and +250 ms.")
    duration = float(audio["duration_s"])
    offset = float(audio.get("offset_ms") or 0) + nudge_ms
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(offset) or abs(offset) > 10000:
        raise ValueError("The adjusted offset lies outside the supported grid.")
    timeline = []
    index_map: dict[int, int] = {}
    for previous, beat in enumerate(audio["beats"]):
        time = round(float(beat["time_s"]) + nudge_ms / 1000, 4)
        if 0 <= time < duration:
            index_map[previous] = len(timeline)
            timeline.append({**beat, "time_s": time, "index": len(timeline)})
    if len(timeline) < 2:
        raise ValueError("The adjusted grid must leave at least two beats inside the recording.")

    # Only grid annotations move. Actual onsets, tempo and the recording do not.
    patterns = {**(audio.get("musical_patterns") or {})}
    if "section_changes" in patterns:
        patterns["section_changes"] = [
            {**cue, "beat_index": index_map[old], "time_s": timeline[index_map[old]]["time_s"]}
            for cue in patterns["section_changes"] if (old := cue["beat_index"]) in index_map
        ]
    if "cadence_windows" in patterns:
        patterns["cadence_windows"] = [
            {**cue, "sam_beat_index": index_map[end], "start_beat_index": index_map[start],
             "time_s": timeline[index_map[end]]["time_s"]}
            for cue in patterns["cadence_windows"]
            if (end := cue["sam_beat_index"]) in index_map and (start := cue["start_beat_index"]) in index_map
        ]
        patterns["cadence_count"] = len(patterns["cadence_windows"])
    if "tala_cycles_estimated" in patterns:
        patterns["tala_cycles_estimated"] = round(len(timeline) / max(1, int(audio.get("tala_beats") or 1)), 2)
    result = {
        **audio, "beats": timeline, "beat_count": len(timeline), "offset_ms": offset,
        "first_sam_index": next((i for i, b in enumerate(timeline) if b.get("is_sam")), None),
        "musical_patterns": patterns,
    }
    # User correction of an estimated grid is not independent verification.
    result.pop("verified_beats_s", None)
    return result
