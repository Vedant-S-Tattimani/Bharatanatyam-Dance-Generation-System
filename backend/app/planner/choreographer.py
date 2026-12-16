"""
choreographer.py – Step 4: Beat-synchronized Bharatanatyam choreography planner.

Maps clean adavu phrase units from the catalogue onto an analyzed song's Adi Tala
avartanam beat grid on a strictly constant-FPS timeline, optimizes tempo/pose/hand
continuity + adavu diversity across joins, blends boundaries without inventing
missing hand poses, and measures:
  - Frame quantization check: timeline events vs detected/verified beats (<= 25ms median, <= 60ms max)
  - Planned foot strikes vs song beats (against same-tempo chance, labeled verified vs unverified)
  - Separate transition jumps: body, hands (real detections only), and stance foot sliding
  - Optional bounded mudra prior from a trained landmark classifier (never an expert-choreography label)
  - Optional bounded recorded-join prior from trained boundary-flow features (join ordering only)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from app.audio.analyzer import compute_beat_error_ms
from app.motion.extractor import L_AN, L_FOOT, R_AN, R_FOOT, compare_foot_strikes_to_beats

# Coarse expected energy of each adavu family, used only as a small selection bias
# so vigorous passages favour jumps/footwork and quiet passages favour lyrical units.
ADAVU_ENERGY: dict[str, float] = {
    "DhalankuAdavu": 0.50,
    "KarthariAdavu": 0.70,
    "KattiAdavu": 0.60,
    "KudithuMettuAdavu": 0.90,
    "MandiAdavu": 0.65,
    "Nattadavu": 0.45,
    "ParavalAdavu": 0.70,
    "SarukkalAdavu": 0.55,
    "ThaThaiThaHaAdavu": 0.80,
    "ThaThaiThamAdavu": 0.75,
    "ThahathaJamTharithaAdavu": 0.70,
    "ThaiThaiThaThamAdavu": 0.70,
    "ThaiyaThaihiAdavu": 0.60,
    "Thattadavu": 0.55,
    "ThattimettuAdavu": 0.60,
    "TheerumanamAdavu": 0.35,
    "UthplavanaAdavu": 0.95,
    "UtsangaAdavu": 0.40,
}

CADENCE_ADAVUS = frozenset({
    "TheerumanamAdavu",
    "MandiAdavu",
    "KattiAdavu",
    "ThaiThaiThaThamAdavu",
    "ThaThaiThaHaAdavu",
})
LYRICAL_TISRA_ADAVUS = frozenset({
    "Nattadavu",
    "ParavalAdavu",
    "SarukkalAdavu",
    "ThahathaJamTharithaAdavu",
})
PERCUSSIVE_KHANDA_ADAVUS = frozenset({
    "Thattadavu",
    "KudithuMettuAdavu",
    "ThattimettuAdavu",
    "KarthariAdavu",
})


def _energy_at(energy_curve: list[float] | None, fraction: float) -> float | None:
    """Sample a normalised 0..1 song-energy curve at a relative position."""
    if not energy_curve:
        return None
    idx = int(np.clip(round(fraction * (len(energy_curve) - 1)), 0, len(energy_curve) - 1))
    return float(energy_curve[idx])


def _pose_distance(sig_a: list[list[float]], sig_b: list[list[float]]) -> float:
    """Compute RMS 3D distance between two compact 12-joint pose signatures."""
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 0.5
    a = np.asarray(sig_a, dtype=float)
    b = np.asarray(sig_b, dtype=float)
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1))))


def _hand_pair_distance(
    end_l: list[list[float]] | None,
    end_r: list[list[float]] | None,
    start_l: list[list[float]] | None,
    start_r: list[list[float]] | None,
) -> float:
    """Compute boundary hand-shape mismatch when genuine hand detections exist on both sides."""
    dists = []
    for a, b in ((end_l, start_l), (end_r, start_r)):
        if a and b and len(a) == len(b):
            aa = np.asarray(a, dtype=float)
            bb = np.asarray(b, dtype=float)
            dists.append(float(np.sqrt(np.mean(np.sum((aa - bb) ** 2, axis=-1)))))
    return float(np.mean(dists)) if dists else 0.15


def _normalized_target_energy(
    energy_curve: list[float] | None,
    fraction: float,
    song_intensity: float | None = None,
) -> float | None:
    """Map local song RMS energy onto the adavu energy range [0.35..0.90] so dynamic peaks select vigorous adavus."""
    raw = _energy_at(energy_curve, fraction)
    if raw is None or not energy_curve:
        return None
    lo = float(min(energy_curve))
    hi = float(max(energy_curve))
    span = hi - lo
    rel = (raw - lo) / span if span > 0.04 else raw
    base = float(song_intensity) if song_intensity is not None else raw
    blended = 0.45 * base + 0.55 * rel
    return float(np.clip(0.35 + 0.55 * blended, 0.35, 0.92))


def _infer_tala_cycle(song_beats: list[dict[str, Any]], explicit_tala_beats: int | None = None) -> int:
    """Resolve the active tala's phrase window length in beats (supporting 5, 6, 7, 8, and 14)."""
    if explicit_tala_beats and explicit_tala_beats >= 2:
        return int(explicit_tala_beats)
    max_pos = max((int(b.get("tala_pos") or 0) for b in song_beats), default=0)
    return max_pos if max_pos >= 2 else 8


def _onset_array(values: list[float] | None) -> np.ndarray:
    """Normalise optional analysis input without inventing rhythmic evidence."""
    if not values:
        return np.array([], dtype=float)
    parsed = [float(value) for value in values if isinstance(value, (float, int)) and math.isfinite(value) and value >= 0]
    return np.unique(parsed)


def _window_rhythm(
    beats: list[float], onsets: np.ndarray, accents: np.ndarray,
) -> dict[str, Any] | None:
    span = len(beats) - 1
    if span < 2 or len(onsets) < 4:
        return None
    lo, hi = np.searchsorted(onsets, [beats[0], beats[-1]], side="left")
    density = float((hi - lo) / span)
    beat_period = float(np.median(np.diff(beats)))
    tolerance = min(0.11, 0.20 * beat_period)
    window_peaks = accents[(accents >= beats[0] - tolerance) & (accents < beats[-1] - tolerance)]
    accented_beats = [
        t for t in beats[:-1] if len(window_peaks) and float(np.min(np.abs(window_peaks - t))) <= tolerance
    ]
    # Percussion accents inform a small preference for recorded step density;
    # a drum onset is not a footstep requirement.
    target_density = float(np.clip(0.27 + 0.205 * density + 0.18 * len(accented_beats) / span, .27, .96))
    return {
        "texture": "sparse" if density < .9 else "steady" if density < 1.7 else "busy",
        "onsets_per_beat": round(density, 3),
        "accented_beats_s": accented_beats,
        "target_strikes_per_beat": round(target_density, 3),
        "beat_period_s": beat_period,
        "beat_span": span,
    }


def _rhythm_match(
    context: dict[str, Any] | None, mapped: np.ndarray,
) -> tuple[float, dict[str, Any] | None]:
    if context is None:
        return 0., None
    span = context["beat_span"]
    anchors = np.asarray(context["accented_beats_s"], dtype=float)
    source_rate = len(mapped) / span if len(mapped) else None
    matched = None
    cost = 0.
    if source_rate is not None:
        cost = 1.15 * min(1., abs(source_rate - context["target_strikes_per_beat"]))
        if len(anchors):
            distance = np.min(np.abs(anchors[:, None] - mapped[None, :]), axis=1)
            period = context["beat_period_s"]
            matched = int(np.sum(distance <= min(.12, .20 * period)))
            cost += .30 * float(np.mean(np.clip(distance / max(.09, .33 * period), 0., 1.)))
    return cost, {
        "texture": context["texture"],
        "onsets_per_beat": context["onsets_per_beat"],
        "accented_beats": len(anchors),
        "target_strikes_per_beat": context["target_strikes_per_beat"],
        "source_strikes_per_beat": round(source_rate, 3) if source_rate is not None else None,
        "matched_accents": matched,
    }


def _select_unit_sequence(
    units: list[dict[str, Any]],
    song_beats: list[dict[str, Any]],
    song_bpm: float,
    allowed_adavus: set[str] | None = None,
    include_unconfirmed: bool = False,
    exclude_stems: set[str] | None = None,
    energy_curve: list[float] | None = None,
    song_duration_s: float = 0.0,
    seed: int = 42,
    mudra_annotations: dict[str, Any] | None = None,
    mudra_weight: float = 0.35,
    transition_prior: Any | None = None,
    transition_weight: float = 0.35,
    song_intensity: float | None = None,
    tala_beats: int | None = None,
    nadai: dict[str, Any] | None = None,
    inferred_sam: bool = False,
    root: Path | None = None,
    percussive_onsets: list[float] | None = None,
    strong_onsets: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Partition the song, then search competing paths across the entire sequence."""
    excluded_norm = {s.lower() for s in (exclude_stems or set()) if s}
    pool = [
        u
        for u in units
        if (include_unconfirmed or u.get("confirmed", True))
        and (not allowed_adavus or u["adavu"] in allowed_adavus)
        and u["source_stem"].lower() not in excluded_norm
        and len(u.get("beat_times_s", [])) >= 2
    ]
    if not pool or len(song_beats) < 2:
        return []

    rng = np.random.default_rng(seed)
    beat_times = [float(b["time_s"]) for b in song_beats]
    if not np.isfinite(beat_times).all() or not np.all(np.diff(beat_times) > 0):
        raise NoMatchingPhrasesError("Expected strictly increasing beat timestamps.")
    cycle = _infer_tala_cycle(song_beats, tala_beats)
    lengths = {len(u["beat_times_s"]) - 1 for u in pool}
    windows = _partition_beats(song_beats, lengths, cycle, inferred_sam)
    energies = [b.get("energy") for b in song_beats[:-1]]
    use_energy = all(e is not None for e in energies)
    low, high = (min(energies), max(energies)) if use_energy else (0., 0.)
    gati = str((nadai or {}).get("gati", "")).lower()
    confident = float((nadai or {}).get("confidence") or 0) >= 0.20
    preferred = {"tisra": LYRICAL_TISRA_ADAVUS, "khanda": PERCUSSIVE_KHANDA_ADAVUS}.get(gati, set())
    beam: list[tuple[float, list[dict[str, Any]]]] = [(0., [])]
    endpoints: dict[tuple[str, int], dict[str, Any]] = {}
    audible_onsets = _onset_array(percussive_onsets)
    loud_onsets = _onset_array(strong_onsets)

    for start, end in windows:
        target = beat_times[start:end + 1]
        span = end - start
        rhythm = _window_rhythm(target, audible_onsets, loud_onsets)
        bpm = 60 * span / (target[-1] - target[0])
        cadence = bool(song_beats[end].get("is_cadence_end"))
        if use_energy:
            energy = _normalized_target_energy([low, float(np.mean(energies[start:end])), high], 0.5, song_intensity)
        else:
            energy = _normalized_target_energy(
                energy_curve, target[0] / max(song_duration_s, beat_times[-1], 1e-6), song_intensity,
            )

        candidates = []
        for u in pool:
            available = len(u["beat_times_s"]) - 1
            if available < span or (span in lengths and available != span):
                continue
            src = u["beat_times_s"][:span + 1]
            ann = (mudra_annotations or {}).get(str(u["unit_id"]), {})
            labels = [str(x) for x in ann.get("labels", []) if x]
            confidence = max(float(ann.get(side, {}).get("confidence", 0)) for side in ("left", "right"))
            strikes = u.get("foot_strikes") or []
            mapped_strikes = _mapped_strike_times(src, target, strikes)
            strike_cost, strike_count = _strike_fit(src, target, strikes, mapped=mapped_strikes)
            rhythm_cost, rhythm_report = _rhythm_match(rhythm, mapped_strikes)
            terms = dict(
                length=0.1 * (available - span),
                tempo=1.5 * abs(math.log2(max(bpm, 30.) / max(float(u["bpm"]), 30.))),
                coverage=-0.35 * (float(u["left_hand_ratio"]) + float(u["right_hand_ratio"])),
                energy=abs(ADAVU_ENERGY.get(u["adavu"], 0.5) - energy) * 2.0 if energy is not None else 0.,
                strikes=strike_cost,
                rhythm_texture=rhythm_cost,
                mudra=-mudra_weight * 0.25 * confidence if labels else 0.,
                cadence=-0.55 if cadence and u["adavu"] in CADENCE_ADAVUS else 0.,
                nadai=-0.22 if confident and u["adavu"] in preferred else 0.,
                tie_break=float(rng.uniform(0., 1e-9)),
            )
            candidates.append({
                "unit": u, "cost_terms": terms, "song_beat_start_idx": start, "song_beat_end_idx": end,
                "window_end_idx": end, "window_bpm": round(bpm, 2), "target_beats_s": target,
                "src_beats_s": src, "section_start": bool(song_beats[start].get("is_section_start")),
                "is_sam_start": bool(song_beats[start].get("is_sam")), "is_cadence_end": cadence,
                "target_energy": round(energy, 4) if energy is not None else None,
                "mudra_labels": labels, "mudra_confidence": round(confidence, 4),
                "source_strike_count": strike_count,
                "audio_rhythm": rhythm_report,
            })

        # Bound prior inference per path, retaining the strongest local alternatives.
        choices = sorted(candidates, key=lambda c: sum(c["cost_terms"].values()))[:32]
        extensions = []
        for total, path in beam:
            prev = path[-1] if path else None
            prior = [None] * len(choices)
            boundary = None
            if prev:
                full = len(prev["src_beats_s"]) == len(prev["unit"]["beat_times_s"])
                boundary = _exit_signature(prev, root, endpoints)
                if full and getattr(transition_prior, "available", False):
                    prior = transition_prior.score_many(prev["unit"], [c["unit"] for c in choices])
            for item, score in zip(choices, prior):
                terms = item["cost_terms"].copy()
                terms.update(_join_cost(path, item, boundary, score, transition_weight, mudra_weight))
                cost = sum(terms.values())
                extensions.append((total + cost, path, {
                    **item, "cost_terms": terms, "total_cost": cost,
                    "transition_score": round(float(score), 4) if score is not None else None,
                }))

        # Keep distinct exits so a cheap opening cannot displace every future-compatible pose.
        beam = []
        seen = set()
        for total, path, item in sorted(extensions, key=lambda row: row[0]):
            uid = item["unit"]["unit_id"]
            if uid not in seen:
                seen.add(uid)
                beam.append((total, path + [item]))
            if len(beam) == 8:
                break
    return beam[0][1]


def _partition_beats(
    beats: list[dict[str, Any]], lengths: set[int], cycle: int, inferred_sam: bool,
) -> list[tuple[int, int]]:
    """Minimum-cost tiling on the actual beat grid. Never cross a hard boundary."""
    limit = min(max(lengths), cycle if cycle <= 8 else cycle // 2)
    costs = [0.]
    parent = [0]
    floor = 0
    for end in range(1, len(beats)):
        options = []
        for start in range(max(floor, end - limit), end):
            span = end - start
            # Prefer a full opening over an abbreviated pickup of equal cost.
            crop = 0. if span in lengths else 2.0 + (0.2 if start == floor else 0.)
            # Break ties in favor of covering more intervals with intact units.
            if span not in lengths:
                crop += 0.06 * span
            fragment = 1.5 if span == 1 else 0.
            sam = 0.3 if beats[start].get("is_sam") else 0.
            options.append((costs[start] + 1 + crop + fragment - sam, start))
        cost, prev = min(options)
        costs.append(cost)
        parent.append(prev)
        beat = beats[end]
        if (beat.get("is_section_start") or beat.get("is_cadence_end")
                or (beat.get("is_sam") and not inferred_sam)):
            floor = end
    result = []
    end = len(beats) - 1
    while end:
        result.append((parent[end], end))
        end = parent[end]
    return result[::-1]


def _mapped_strike_times(src: list[float], target: list[float], strikes: list[dict[str, Any]]) -> np.ndarray:
    times = [float(s["time_s"]) for s in strikes if src[0] <= s["time_s"] <= src[-1]]
    if not times:
        return np.array([], dtype=float)
    tb, sb = _build_beat_locked_warp(src, target, 0., strikes)
    return np.interp(times, sb, tb)


def _strike_fit(
    src: list[float], target: list[float], strikes: list[dict[str, Any]], *, mapped: np.ndarray | None = None,
) -> tuple[float, int]:
    """Score the same warp used for execution. Discourage sparse or absent contacts."""
    if mapped is None:
        mapped = _mapped_strike_times(src, target, strikes)
    if not len(mapped):
        return 3., 0
    distances = np.abs(mapped[:, None] - np.asarray(target))
    errors = distances.min(axis=1)
    covered = len(set(distances.argmin(axis=1)))
    sparse = 3.0 * max(0., 0.65 - covered / (len(target) - 1))
    return float(3 * errors.mean() + 7 * errors.max() + sparse), len(mapped)


def _exit_signature(
    item: dict[str, Any], root: Path | None, cache: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any] | None:
    """Read the actual cut point for excerpts. Never use a full-unit prior there."""
    u = item["unit"]
    if len(item["src_beats_s"]) == len(u["beat_times_s"]):
        return u
    if root is None:
        return None
    key = (u["unit_id"], len(item["src_beats_s"]))
    if key not in cache:
        from app.catalogue.builder import _hand_signature, _pose_signature

        try:
            frames = json.loads((root / u["motion_path"]).read_text(encoding="utf-8"))["frames"]
            cut = item["src_beats_s"][-1]
            frame = min(frames[u["start_frame"]:u["end_frame"] + 1], key=lambda f: abs(f["t"] - cut))
            cache[key] = {
                "end_pose": _pose_signature(frame),
                "end_left_hand": _hand_signature(frame, "left_hand_rel"),
                "end_right_hand": _hand_signature(frame, "right_hand_rel"),
            }
        except (OSError, ValueError, IndexError, KeyError, TypeError, AttributeError):
            # Missing candidates are never substituted at execution. The selected
            # segment is checked by the motion loader before producing any job.
            return None
    return cache[key]


def _join_cost(
    path: list[dict[str, Any]], item: dict[str, Any], boundary: dict[str, Any] | None,
    score: float | None, transition_weight: float, mudra_weight: float,
) -> dict[str, float]:
    terms = dict(pose=0., excerpt_pose=0., hands=0., stance=0., repetition=0., reused_excerpt=0., transition=0.)
    if not path:
        return terms
    u = item["unit"]
    prev = path[-1]
    if boundary:
        pose = boundary["end_pose"]
        start = u["start_pose"]
        key = "pose" if boundary is prev["unit"] else "excerpt_pose"
        terms[key] = 2.0 * _pose_distance(pose, start)
        if len(pose) == len(start) == 12:
            # The transition metric uses the worst supporting foot. RMS across
            # both ankles can hide a large horizontal displacement on one side.
            step = np.asarray(pose[-2:]) - np.asarray(start[-2:])
            horizontal = np.linalg.norm(step[:, [0, 2]], axis=1)
            terms["stance"] = 2.2 * float(horizontal.max())
        terms["hands"] = 1.6 * _hand_pair_distance(
            boundary.get("end_left_hand"), boundary.get("end_right_hand"),
            u.get("start_left_hand"), u.get("start_right_hand"),
        )
    else:
        terms["excerpt_pose"] = 1.
    if score is not None:
        terms["transition"] = transition_weight * (1. - score)
    if prev["unit"]["adavu"] == u["adavu"]:
        terms["repetition"] += 0.85
    if any(s["unit"]["adavu"] == u["adavu"] for s in path[-4:]):
        terms["repetition"] += 0.65
    if any(s["unit"]["adavu"] == u["adavu"] for s in path[-3:-1]):
        terms["repetition"] += 0.25
    if any(s["unit"]["source_stem"] == u["source_stem"] for s in path[-3:]):
        terms["repetition"] += 0.30
    # Keep motifs available, but do not forget the identical recording when it
    # drops out of the short family/source recency window. A bounded soft cost
    # still allows repeats if compatible alternatives fail musical/pose checks.
    if any(s["unit"]["unit_id"] == u["unit_id"] for s in path[-3:]):
        terms["repetition"] += 0.08
    distant_uses = sum(s["unit"]["unit_id"] == u["unit_id"] for s in path[:-3])
    terms["reused_excerpt"] = min(4.2, 2.2 * distant_uses)
    if len(path) >= 2 and u["source_stem"] == prev["unit"]["source_stem"] == path[-2]["unit"]["source_stem"]:
        terms["repetition"] += 0.9
    terms["mudra_repeat"] = mudra_weight * 0.20 * len(set(prev["mudra_labels"]).intersection(item["mudra_labels"]))
    return terms


def _build_beat_locked_warp(
    src_beats_s: list[float],
    target_beats_s: list[float],
    unit_t0: float,
    foot_strikes: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a strictly monotonic piecewise-linear time-warp (target_anchors -> src_rel_anchors)
    that keeps phrase boundaries locked to target_beats_s while phase-locking recorded foot
    strikes directly onto their nearest song beats cleanly.
    """
    sb_rel = np.asarray(src_beats_s, dtype=float) - unit_t0
    tb = np.asarray(target_beats_s, dtype=float)
    if len(sb_rel) < 2 or len(tb) < 2 or not foot_strikes:
        return tb, sb_rel

    beat_period = float(np.median(np.diff(tb))) if len(tb) >= 2 else 0.5
    min_gap_tgt = max(0.10, 0.35 * beat_period)
    min_gap_src = 0.08

    pairs: list[tuple[float, float]] = [(float(tb[0]), float(sb_rel[0]))]
    for st in foot_strikes:
        st_rel = float(st["time_s"]) - unit_t0
        if st_rel <= float(sb_rel[0]) + min_gap_src or st_rel >= float(sb_rel[-1]) - min_gap_src:
            continue
        approx_tgt = float(np.interp(st_rel, sb_rel, tb))
        snapped_tgt = float(min(tb, key=lambda b: abs(float(b) - approx_tgt)))
        if snapped_tgt <= float(tb[0]) + min_gap_tgt or snapped_tgt >= float(tb[-1]) - min_gap_tgt:
            continue
        pairs.append((snapped_tgt, st_rel))
    pairs.append((float(tb[-1]), float(sb_rel[-1])))

    # Sort & enforce strict monotonicity and smooth playback rate [0.30x .. 3.20x]
    pairs.sort(key=lambda p: p[0])
    cleaned: list[tuple[float, float]] = [pairs[0]]
    end_tgt, end_src = pairs[-1]
    for tgt_a, src_a in pairs[1:-1]:
        prev_tgt, prev_src = cleaned[-1]
        dt_t = tgt_a - prev_tgt
        ds_s = src_a - prev_src
        rem_t = end_tgt - tgt_a
        rem_s = end_src - src_a
        if dt_t < min_gap_tgt or ds_s < min_gap_src or rem_t < min_gap_tgt or rem_s < min_gap_src:
            continue
        rate_in = ds_s / max(dt_t, 1e-4)
        rate_out = rem_s / max(rem_t, 1e-4)
        if 0.30 <= rate_in <= 3.20 and 0.30 <= rate_out <= 3.20:
            cleaned.append((tgt_a, src_a))
    cleaned.append((end_tgt, end_src))

    # Re-introduce unanchored interior beat ticks along the strike-aligned contour
    # Snapshot sorted baseline BEFORE appending so np.interp receives strictly sorted xp.
    base_tgts = [p[0] for p in cleaned]
    base_srcs = [p[1] for p in cleaned]
    for k in range(1, len(tb) - 1):
        bt = float(tb[k])
        if any(abs(bt - at) < min_gap_tgt for at in base_tgts):
            continue
        src_at_bt = float(np.interp(bt, base_tgts, base_srcs))
        cleaned.append((bt, src_at_bt))
    cleaned.sort(key=lambda p: p[0])

    return (
        np.array([p[0] for p in cleaned], dtype=float),
        np.array([p[1] for p in cleaned], dtype=float),
    )


def _sample_unit_at_times(
    unit_frames: list[dict[str, Any]],
    unit_t0: float,
    src_beats_s: list[float],
    target_beats_s: list[float],
    out_times: np.ndarray,
    travel_offset: float,
    warp_tb: np.ndarray | None = None,
    warp_sb_rel: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Sample a phrase unit on explicit constant-FPS timestamps without inventing missing hand poses."""
    if len(out_times) == 0:
        return []

    src_rel_times = np.array([float(fr["t"]) - unit_t0 for fr in unit_frames], dtype=float)
    sb = warp_sb_rel if warp_sb_rel is not None else (np.asarray(src_beats_s, dtype=float) - unit_t0)
    tb = warp_tb if warp_tb is not None else np.asarray(target_beats_s, dtype=float)
    mapped_src_rel = np.interp(out_times, tb, sb)

    src_pose = np.array([fr["pose_world"] for fr in unit_frames], dtype=float)
    src_tx = np.array([float(fr.get("travel_x") or 0.0) for fr in unit_frames], dtype=float)
    src_jy = np.array([float(fr.get("jump_y") or 0.0) for fr in unit_frames], dtype=float)
    src_fl = np.array([float(fr.get("foot_l_y") or 0.0) for fr in unit_frames], dtype=float)
    src_fr = np.array([float(fr.get("foot_r_y") or 0.0) for fr in unit_frames], dtype=float)

    n_src = len(unit_frames)
    src_f_pos = np.interp(mapped_src_rel, src_rel_times, np.arange(n_src, dtype=float))

    sampled: list[dict[str, Any]] = []
    for k, out_t in enumerate(out_times):
        pos = float(np.clip(src_f_pos[k], 0.0, n_src - 1.0))
        i0 = int(math.floor(pos))
        i1 = min(n_src - 1, i0 + 1)
        alpha = pos - i0

        pose = (1.0 - alpha) * src_pose[i0] + alpha * src_pose[i1]
        tx = float((1.0 - alpha) * src_tx[i0] + alpha * src_tx[i1]) + travel_offset
        jy = float((1.0 - alpha) * src_jy[i0] + alpha * src_jy[i1])
        fl = float((1.0 - alpha) * src_fl[i0] + alpha * src_fl[i1])
        fr_y = float((1.0 - alpha) * src_fr[i0] + alpha * src_fr[i1])

        lh0, lh1 = unit_frames[i0].get("left_hand_rel"), unit_frames[i1].get("left_hand_rel")
        rh0, rh1 = unit_frames[i0].get("right_hand_rel"), unit_frames[i1].get("right_hand_rel")

        if lh0 is not None and lh1 is not None:
            lh_out = np.round((1.0 - alpha) * np.asarray(lh0, dtype=float) + alpha * np.asarray(lh1, dtype=float), 4).tolist()
        else:
            lh_out = unit_frames[i0 if alpha < 0.5 else i1].get("left_hand_rel")

        if rh0 is not None and rh1 is not None:
            rh_out = np.round((1.0 - alpha) * np.asarray(rh0, dtype=float) + alpha * np.asarray(rh1, dtype=float), 4).tolist()
        else:
            rh_out = unit_frames[i0 if alpha < 0.5 else i1].get("right_hand_rel")

        fe0, fe1 = unit_frames[i0].get("face_expr"), unit_frames[i1].get("face_expr")
        if fe0 is not None and fe1 is not None:
            fe_out = np.round((1.0 - alpha) * np.asarray(fe0, dtype=float) + alpha * np.asarray(fe1, dtype=float), 4).tolist()
        else:
            fe_out = unit_frames[i0 if alpha < 0.5 else i1].get("face_expr")

        fa0, fa1 = unit_frames[i0].get("face_arkit"), unit_frames[i1].get("face_arkit")
        if fa0 is not None and fa1 is not None:
            fa_out = np.round((1.0 - alpha) * np.asarray(fa0, dtype=float) + alpha * np.asarray(fa1, dtype=float), 3).tolist()
        else:
            fa_out = unit_frames[i0 if alpha < 0.5 else i1].get("face_arkit")

        sampled.append({
            "t": round(float(out_t), 4),
            "pose_world": np.round(pose, 4).tolist(),
            "travel_x": round(tx, 4),
            "jump_y": round(jy, 4),
            "foot_l_y": round(fl, 4),
            "foot_r_y": round(fr_y, 4),
            "left_hand_rel": lh_out,
            "right_hand_rel": rh_out,
            "face_expr": fe_out,
            "face_arkit": fa_out,
        })
    return sampled


def _blend_boundary_symmetric(
    frames: list[dict[str, Any]],
    join_idx: int,
    half_win: int = 5,
) -> None:
    """
    Smoothly blend body pose, travel_x, and real hand detections across join_idx-1 -> join_idx.
    Uses a symmetric midpoint transition so neither tail nor head suffers a step jump,
    and NEVER invents missing hand poses (None remains None everywhere).
    """
    n = len(frames)
    left_len = min(half_win, join_idx)
    right_len = min(half_win, n - join_idx)
    if left_len < 2 or right_len < 2:
        return

    f_prev = frames[join_idx - 1]
    f_next = frames[join_idx]
    p_prev = np.asarray(f_prev["pose_world"], dtype=float)
    p_next = np.asarray(f_next["pose_world"], dtype=float)
    p_mid = 0.5 * (p_prev + p_next)

    tx_prev = float(f_prev["travel_x"])
    tx_next = float(f_next["travel_x"])
    tx_mid = 0.5 * (tx_prev + tx_next)

    # Blend left side (tail approaching join -> midpoint)
    for k in range(left_len):
        idx = join_idx - left_len + k
        # Smooth ramp up to the averaged join target.
        alpha = (k + 1) / (left_len + 1)
        ease = 0.5 * (1.0 - math.cos(math.pi * alpha)) * 0.5
        cur_p = np.asarray(frames[idx]["pose_world"], dtype=float)
        frames[idx]["pose_world"] = np.round((1.0 - ease * 2) * cur_p + (ease * 2) * p_mid, 4).tolist()
        frames[idx]["travel_x"] = round((1.0 - ease * 2) * float(frames[idx]["travel_x"]) + (ease * 2) * tx_mid, 4)

    # Blend right side (midpoint -> head departing join)
    for k in range(right_len):
        idx = join_idx + k
        alpha = (right_len - k) / (right_len + 1)
        ease = 0.5 * (1.0 - math.cos(math.pi * alpha))
        cur_p = np.asarray(frames[idx]["pose_world"], dtype=float)
        frames[idx]["pose_world"] = np.round((1.0 - ease) * cur_p + ease * p_mid, 4).tolist()
        frames[idx]["travel_x"] = round((1.0 - ease) * float(frames[idx]["travel_x"]) + ease * tx_mid, 4)

    # The live rig uses these scalar channels for vertical root movement and
    # contact independently of pose_world. A smooth body with a discontinuous
    # ankle/jump signal still jolts at the seam. Never move a sampled ground
    # contact or turn a clearly airborne original sample into a new contact.
    for key in ("jump_y", "foot_l_y", "foot_r_y"):
        prev_height = f_prev.get(key)
        next_height = f_next.get(key)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (prev_height, next_height)):
            continue
        midpoint = (float(prev_height) + float(next_height)) * 0.5
        for idx, progress in (
            [(join_idx - left_len + k, (k + 1) / (left_len + 1)) for k in range(left_len)]
            + [(join_idx + k, (right_len - k) / (right_len + 1)) for k in range(right_len)]
        ):
            h = frames[idx].get(key)
            if not isinstance(h, (int, float)) or not math.isfinite(h):
                continue
            contact_signal = key != "jump_y"
            if contact_signal and h <= 0.055:
                continue
            ease = 0.5 * (1.0 - math.cos(math.pi * progress))
            height = (1.0 - ease) * float(h) + ease * midpoint
            if contact_signal:
                height = max(0.055 + 0.0001, height)
                if h > 0.085:
                    height = max(0.085 + 0.0001, height)
            frames[idx][key] = round(height, 4)

    # Symmetric hand & face expression crossfade ONLY over detected pairs (never invent missing signals!)
    for key in ("left_hand_rel", "right_hand_rel", "face_expr", "face_arkit"):
        hp0 = f_prev.get(key)
        hn0 = f_next.get(key)
        if hp0 is None or hn0 is None:
            continue
        h_mid = 0.5 * (np.asarray(hp0, dtype=float) + np.asarray(hn0, dtype=float))
        for k in range(left_len):
            idx = join_idx - left_len + k
            cur_h = frames[idx].get(key)
            if cur_h is None:
                continue
            alpha = (k + 1) / (left_len + 1)
            ease = 0.5 * (1.0 - math.cos(math.pi * alpha))
            frames[idx][key] = np.round((1.0 - ease) * np.asarray(cur_h, dtype=float) + ease * h_mid, 4).tolist()
        for k in range(right_len):
            idx = join_idx + k
            cur_h = frames[idx].get(key)
            if cur_h is None:
                continue
            alpha = (right_len - k) / (right_len + 1)
            ease = 0.5 * (1.0 - math.cos(math.pi * alpha))
            frames[idx][key] = np.round((1.0 - ease) * np.asarray(cur_h, dtype=float) + ease * h_mid, 4).tolist()


def _compute_transition_metrics(
    frames: list[dict[str, Any]],
    boundary_indices: list[int],
) -> dict[str, Any]:
    """Compute separate transition jump metrics for body, real hands, and stance foot sliding."""
    body_jumps: list[float] = []
    hand_jumps: list[float] = []
    foot_slides: list[float] = []

    for idx in boundary_indices:
        if idx <= 0 or idx >= len(frames):
            continue
        f0, f1 = frames[idx - 1], frames[idx]
        p0 = np.asarray(f0["pose_world"], dtype=float)
        p1 = np.asarray(f1["pose_world"], dtype=float)
        body_jumps.append(float(np.sqrt(np.mean(np.sum((p1 - p0) ** 2, axis=-1)))))

        # Foot sliding across the stance/lowest grounded foot (X+Z plane including travel_x)
        fl0, fr0 = float(f0.get("foot_l_y", 0.0)), float(f0.get("foot_r_y", 0.0))
        fl1, fr1 = float(f1.get("foot_l_y", 0.0)), float(f1.get("foot_r_y", 0.0))
        slides = []
        if fl0 <= 0.12 and fl1 <= 0.12:
            dx_a = (p1[L_AN, 0] + float(f1["travel_x"])) - (p0[L_AN, 0] + float(f0["travel_x"]))
            dz_a = p1[L_AN, 2] - p0[L_AN, 2]
            dx_f = (p1[L_FOOT, 0] + float(f1["travel_x"])) - (p0[L_FOOT, 0] + float(f0["travel_x"]))
            dz_f = p1[L_FOOT, 2] - p0[L_FOOT, 2]
            slides.append(0.5 * (math.hypot(dx_a, dz_a) + math.hypot(dx_f, dz_f)))
        if fr0 <= 0.12 and fr1 <= 0.12:
            dx_a = (p1[R_AN, 0] + float(f1["travel_x"])) - (p0[R_AN, 0] + float(f0["travel_x"]))
            dz_a = p1[R_AN, 2] - p0[R_AN, 2]
            dx_f = (p1[R_FOOT, 0] + float(f1["travel_x"])) - (p0[R_FOOT, 0] + float(f0["travel_x"]))
            dz_f = p1[R_FOOT, 2] - p0[R_FOOT, 2]
            slides.append(0.5 * (math.hypot(dx_a, dz_a) + math.hypot(dx_f, dz_f)))
        if not slides:
            # Fallback to lower foot across join when both slightly above baseline threshold
            if min(fl0, fl1) <= min(fr0, fr1):
                dx = (p1[L_AN, 0] + float(f1["travel_x"])) - (p0[L_AN, 0] + float(f0["travel_x"]))
                dz = p1[L_AN, 2] - p0[L_AN, 2]
            else:
                dx = (p1[R_AN, 0] + float(f1["travel_x"])) - (p0[R_AN, 0] + float(f0["travel_x"]))
                dz = p1[R_AN, 2] - p0[R_AN, 2]
            slides.append(math.hypot(dx, dz))
        foot_slides.append(float(max(slides)))

        for key in ("left_hand_rel", "right_hand_rel"):
            h0, h1 = f0.get(key), f1.get(key)
            if h0 is not None and h1 is not None:
                ha0 = np.asarray(h0, dtype=float)
                ha1 = np.asarray(h1, dtype=float)
                hand_jumps.append(float(np.sqrt(np.mean(np.sum((ha1 - ha0) ** 2, axis=-1)))))

    def _stats(vals: list[float]) -> dict[str, float | int | None]:
        if not vals:
            return {"count": 0, "median_torso": None, "max_torso": None}
        return {
            "count": len(vals),
            "median_torso": round(float(np.median(vals)), 4),
            "max_torso": round(float(np.max(vals)), 4),
        }

    return {
        "transition_count": len(boundary_indices),
        "body": _stats(body_jumps),
        "hands": _stats(hand_jumps),
        "foot_sliding": _stats(foot_slides),
    }


def _map_planned_foot_strikes(
    schedule: list[dict[str, Any]],
    motion_cache: dict[str, dict[str, Any]],
    song_beats_s: list[float],
    beat_source: str,
    bpm: float,
    fps: float,
) -> dict[str, Any]:
    """Map planned source foot strikes into the generated timeline and compare to song beats at the same tempo."""
    mapped_strikes: list[dict[str, Any]] = []
    seen_times: list[float] = []

    for item in schedule:
        u = item["unit"]
        # Read strikes from unit metadata or freshly loaded motion JSON
        unit_strikes = u.get("foot_strikes")
        if unit_strikes is None:
            m_data = motion_cache.get(u["motion_path"], {})
            unit_strikes = [
                st for st in m_data.get("foot_strikes", [])
                if u["start_frame"] <= int(st["frame"]) <= u["end_frame"]
            ]
        sb = np.asarray(item.get("warp_src_s") or item["src_beats_s"], dtype=float)
        tb = np.asarray(item.get("warp_tgt_s") or item["target_beats_s"], dtype=float)
        for st in unit_strikes:
            st_t = float(st["time_s"])
            if st_t < sb[0] - 0.05 or st_t > sb[-1] + 0.05:
                continue
            out_t = float(np.interp(st_t, sb, tb))
            if any(abs(out_t - prev_t) < 0.12 for prev_t in seen_times):
                continue
            seen_times.append(out_t)
            mapped_strikes.append({
                "frame": int(round((out_t - schedule[0]["target_beats_s"][0]) * fps)),
                "time_s": round(out_t, 4),
                "side": st["side"],
                "adavu": u["adavu"],
            })

    comp = compare_foot_strikes_to_beats(mapped_strikes, song_beats_s, fps=fps)
    period_ms = round(60000.0 / bpm, 2) if bpm > 0 else None
    rand_ms = round(period_ms * 0.25, 2) if period_ms else None
    frac_period = round(comp["median_ms"] / period_ms, 3) if (comp["median_ms"] is not None and period_ms) else None
    return {
        **comp,
        "beat_source": beat_source,
        "beat_period_ms": period_ms,
        "err_frac_of_period": frac_period,
        "same_tempo_random_baseline_ms": rand_ms,
    }


class NoMatchingPhrasesError(RuntimeError):
    """The song grid or selection constraints prevent scheduling a phrase."""


def plan_choreography(
    audio_analysis: dict[str, Any],
    catalogue: dict[str, Any],
    root: Path,
    fps: float = 30.0,
    allowed_adavus: set[str] | None = None,
    include_unconfirmed: bool = False,
    exclude_stems: set[str] | None = None,
    blend_frames: int = 10,
    seed: int = 42,
    mudra_annotations: dict[str, Any] | None = None,
    mudra_weight: float = 0.35,
    transition_prior: Any | None = None,
    transition_weight: float = 0.35,
    motion_refiner: Any | None = None,
) -> dict[str, Any]:
    """
    Generate a constant-FPS, beat-synchronized choreography timeline for an analyzed song.
    """
    song_beats = audio_analysis.get("beats", [])
    verified_beats_list = audio_analysis.get("verified_beats_s")
    if verified_beats_list:
        eval_beat_times = [float(t) for t in verified_beats_list]
        beat_source = "verified"
    else:
        eval_beat_times = [float(b["time_s"]) for b in song_beats]
        beat_source = "unverified"

    song_bpm = float(audio_analysis.get("bpm_median") or 90.0)
    units = catalogue.get("units", [])

    affect = audio_analysis.get("affect") or {}
    tala_beats = int(audio_analysis.get("tala_beats") or _infer_tala_cycle(song_beats))
    nadai_info = audio_analysis.get("nadai") or (audio_analysis.get("musical_patterns") or {}).get("nadai")
    schedule = _select_unit_sequence(
        units=units,
        song_beats=song_beats,
        song_bpm=song_bpm,
        allowed_adavus=allowed_adavus,
        include_unconfirmed=include_unconfirmed,
        exclude_stems=exclude_stems,
        energy_curve=audio_analysis.get("energy_curve"),
        song_duration_s=float(audio_analysis.get("duration_s") or 0.0),
        seed=seed,
        mudra_annotations=mudra_annotations,
        mudra_weight=mudra_weight,
        transition_prior=transition_prior,
        transition_weight=transition_weight,
        song_intensity=affect.get("intensity_score"),
        tala_beats=tala_beats,
        nadai=nadai_info,
        inferred_sam=audio_analysis.get("sam_source") == "auto_onset_heuristic" and not verified_beats_list,
        root=root,
        percussive_onsets=audio_analysis.get("perc_onsets_s"),
        strong_onsets=audio_analysis.get("strong_onsets_s"),
    )
    if not schedule:
        if len(song_beats) < 2:
            raise NoMatchingPhrasesError(
                "Planning needs at least two beats. Check the offset and tempo or try a longer recording."
            )
        raise NoMatchingPhrasesError(
            "No matching phrase units for this song. Try more adavu families or fewer exclusions."
        )

    # Single uniform constant-FPS grid spanning [first scheduled beat, last scheduled beat]
    t_grid_start = float(schedule[0]["target_beats_s"][0])
    t_grid_end = float(schedule[-1]["target_beats_s"][-1])
    n_grid = max(2, int(round((t_grid_end - t_grid_start) * fps)) + 1)
    grid_times = t_grid_start + np.arange(n_grid, dtype=float) / fps

    motion_cache: dict[str, dict[str, Any]] = {}
    all_frames: list[dict[str, Any]] = []
    boundary_indices: list[int] = []
    timeline_events: list[dict[str, Any]] = []
    prev_travel_end = 0.0
    cursor_idx = 0

    for item_i, item in enumerate(schedule):
        unit = item["unit"]
        mpath = root / unit["motion_path"]
        try:
            if unit["motion_path"] not in motion_cache:
                motion_cache[unit["motion_path"]] = json.loads(mpath.read_text(encoding="utf-8"))
            full_frames = motion_cache[unit["motion_path"]]["frames"]
            start, end = unit["start_frame"], unit["end_frame"]
            if not 0 <= start < end < len(full_frames):
                raise ValueError("invalid frame range")
            u_frames = full_frames[start:end + 1]
            times = np.asarray([f["t"] for f in u_frames], dtype=float)
            if not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
                raise ValueError("invalid motion timestamps")
            for key, count in (("pose_world", 33), ("left_hand_rel", 21), ("right_hand_rel", 21)):
                points = [f[key] for f in u_frames if key == "pose_world" or f.get(key) is not None]
                if points:
                    values = np.asarray(points, dtype=float)
                    if values.shape != (len(points), count, 3) or not np.isfinite(values).all():
                        raise ValueError(key)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise NoMatchingPhrasesError(
                f"Cannot render {unit['unit_id']}. Source motion is missing or invalid."
            ) from exc
        u_t0 = float(u_frames[0]["t"])

        win_end_t = float(item["target_beats_s"][-1])
        if item_i == len(schedule) - 1:
            end_idx = n_grid
        else:
            end_idx = min(n_grid, int(np.searchsorted(grid_times, win_end_t, side="left")))
        if end_idx <= cursor_idx:
            raise NoMatchingPhrasesError(f"Frame rate too low to render {unit['unit_id']}.")

        slice_times = grid_times[cursor_idx:end_idx]
        next_start_tx = float(u_frames[0].get("travel_x") or 0.0)
        offset = max(-1.5, min(1.5, prev_travel_end)) - next_start_tx

        unit_strikes = unit.get("foot_strikes")
        if unit_strikes is None:
            unit_strikes = [
                st for st in motion_cache[unit["motion_path"]].get("foot_strikes", [])
                if unit["start_frame"] <= int(st["frame"]) <= unit["end_frame"]
            ]
        warp_tb, warp_sb_rel = _build_beat_locked_warp(
            src_beats_s=item["src_beats_s"],
            target_beats_s=item["target_beats_s"],
            unit_t0=u_t0,
            foot_strikes=unit_strikes,
        )
        item["warp_tgt_s"] = warp_tb.tolist()
        item["warp_src_s"] = (warp_sb_rel + u_t0).tolist()

        sampled = _sample_unit_at_times(
            unit_frames=u_frames,
            unit_t0=u_t0,
            src_beats_s=item["src_beats_s"],
            target_beats_s=item["target_beats_s"],
            out_times=slice_times,
            travel_offset=offset,
            warp_tb=warp_tb,
            warp_sb_rel=warp_sb_rel,
        )
        for fr in sampled:
            fr["adavu"] = unit["adavu"]
            fr["source_stem"] = unit["source_stem"]
            fr["confirmed"] = unit.get("confirmed", True)

        if all_frames and sampled:
            boundary_indices.append(len(all_frames))
        all_frames.extend(sampled)
        prev_travel_end = float(all_frames[-1]["travel_x"]) if all_frames else 0.0
        cursor_idx = end_idx

        for b_idx, bt in enumerate(item["target_beats_s"][:-1]):
            timeline_events.append({
                "time_s": round(float(bt), 4),
                "unit_id": unit["unit_id"],
                "adavu": unit["adavu"],
                "confirmed": unit.get("confirmed", True),
                "source_stem": unit["source_stem"],
                "is_phrase_start": (b_idx == 0),
                "song_beat_index": item["song_beat_start_idx"] + b_idx,
                "mudra_labels": item["mudra_labels"],
                "mudra_confidence": item["mudra_confidence"],
                "transition_score": item.get("transition_score"),
            })

    # Apply symmetric boundary smoothing after full constant-FPS frame assembly
    half_win = max(2, blend_frames // 2)
    for b_idx in boundary_indices:
        a = np.asarray(all_frames[b_idx - 1]["pose_world"], dtype=float)
        b = np.asarray(all_frames[b_idx]["pose_world"], dtype=float)
        gap = float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1))))
        # Give a larger pose change a little more screen time, not a hard
        # snap at the join. The auto-extension is capped at 80 ms on either
        # side and never changes a phrase beat or a sampled grounded contact.
        extension = min(0.08, max(0., gap - 0.22) * 0.18)
        _blend_boundary_symmetric(all_frames, b_idx, half_win=half_win + round(extension * fps))

    # Apply learned conditional PyTorch temporal motion refinement when available
    refinement_info: dict[str, Any] = {"applied": False, "model": None, "refined_frames": 0}
    if motion_refiner is not None and getattr(motion_refiner, "available", False) and all_frames:
        ec = audio_analysis.get("energy_curve")
        intensity = (audio_analysis.get("affect") or {}).get("intensity_score")
        n_bt = len(eval_beat_times)
        bt_energies = [
            float(_normalized_target_energy(ec, float(k) / max(1, n_bt - 1), intensity) or 0.55)
            for k in range(n_bt)
        ] if ec and n_bt >= 2 else None
        sam_times_s = [float(b["time_s"]) for b in song_beats if b.get("is_sam")]
        cadence_times_s = [float(b["time_s"]) for b in song_beats if b.get("is_cadence_end")]
        refinement_info = motion_refiner.refine_sequence(
            frames=all_frames,
            boundary_indices=boundary_indices,
            beat_times_s=eval_beat_times,
            song_bpm=song_bpm,
            beat_energies=bt_energies,
            sam_times_s=sam_times_s,
            cadence_times_s=cadence_times_s,
        )

    for f_i, fr in enumerate(all_frames):
        fr["f"] = f_i

    quantized_event_times = [round(round((ev["time_s"] - t_grid_start) * fps) / fps + t_grid_start, 4) for ev in timeline_events]
    frame_quantization = compute_beat_error_ms(quantized_event_times, [float(b["time_s"]) for b in song_beats])
    transition_metrics = _compute_transition_metrics(all_frames, boundary_indices)
    planned_strikes = _map_planned_foot_strikes(
        schedule=schedule,
        motion_cache=motion_cache,
        song_beats_s=eval_beat_times,
        beat_source=beat_source,
        bpm=song_bpm,
        fps=fps,
    )

    duration_s = round((len(all_frames) - 1) / fps, 3) if len(all_frames) >= 2 else 0.0
    transition_scores = [
        float(s["transition_score"]) for s in schedule if s.get("transition_score") is not None
    ]
    transition_enabled = bool(
        transition_prior is not None and getattr(transition_prior, "available", False)
    )
    return {
        "song_bpm": round(song_bpm, 2),
        "tala": audio_analysis.get("tala", "Adi"),
        "tala_beats": tala_beats,
        "nadai": nadai_info or {"gati": "chatusra", "subdivision": 4, "confidence": 0.0},
        "sam_aligned_phrases": sum(1 for s in schedule if s.get("is_sam_start")),
        "cadence_hits": sum(1 for s in schedule if s.get("is_cadence_end")),
        "separation_backend": audio_analysis.get("separation_backend"),
        "beat_source": beat_source,
        "affect": audio_analysis.get("affect"),
        "affect_timeline": [
            {
                "time_s": round(float(s["target_beats_s"][0]), 4),
                "target_energy": s["target_energy"],
                "adavu": s["unit"]["adavu"],
            }
            for s in schedule
        ],
        "include_unconfirmed": include_unconfirmed,
        "excluded_stems": sorted(exclude_stems or set()),
        "fps": fps,
        "duration_s": duration_s,
        "n_frames": len(all_frames),
        "phrase_count": len(schedule),
        "sequence_search": {
            "method": "beat partition and beam search",
            "cost": round(sum(s["total_cost"] for s in schedule), 6),
            "full_units": sum(len(s["src_beats_s"]) == len(s["unit"]["beat_times_s"]) for s in schedule),
        },
        "phrase_plan": [
            {
                **{key: value for key, value in s.items() if key != "unit"},
                "unit_id": s["unit"]["unit_id"],
                "adavu": s["unit"]["adavu"],
                "source_stem": s["unit"]["source_stem"],
                "cropped": len(s["src_beats_s"]) < len(s["unit"]["beat_times_s"]),
            }
            for s in schedule
        ],
        "adavus_used": sorted({s["unit"]["adavu"] for s in schedule}),
        "source_stems_used": sorted({s["unit"]["source_stem"] for s in schedule}),
        "frame_quantization_check_ms": frame_quantization,
        "planned_foot_strikes_vs_beats": planned_strikes,
        "transition_metrics": transition_metrics,
        "mudra_planning": {
            "enabled": bool(mudra_annotations),
            "weight": round(float(mudra_weight), 4),
            "annotated_units": len(mudra_annotations or {}),
            "selected_labels": sorted({label for s in schedule for label in s["mudra_labels"]}),
            "basis": "trained-hand-shape-prior" if mudra_annotations else "disabled",
        },
        "transition_planning": {
            "enabled": transition_enabled,
            "weight": round(float(transition_weight), 4),
            "model": getattr(transition_prior, "version", None) if transition_enabled else None,
            "scored_joins": len(transition_scores),
            "mean_score": round(float(np.mean(transition_scores)), 4) if transition_scores else None,
            "basis": "trained-recorded-join-prior" if transition_enabled else "disabled",
            "scope": "bounded join ordering from recorded motion; not expert choreography",
        },
        "motion_refinement": refinement_info,
        "timeline_events": timeline_events,
        "frames": all_frames,
    }
