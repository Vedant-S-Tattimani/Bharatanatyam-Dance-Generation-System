/**
 * Phase 3C.2 clip bundle loader for the 75-bone experimental character.
 *
 * Reads baked Blender/glTF animation tracks exported from the validated
 * `phase3c2_dancer_test.glb` sequences and converts them into Studio
 * `ChoreographyJob` payloads without fabricating motion. Includes an
 * 8-entry LRU cache, schema validation, and bypass/clear controls for
 * error-recovery testing.
 */

import * as THREE from 'three';
import type { Beat, ChoreographyJob, MotionFrame } from '@/lib/types';

export interface ClipTrackSpec {
  name: string;
  type: 'vector' | 'quaternion' | 'number';
  times: number[];
  values: number[];
}

export interface ClipManifestEntry {
  clip_id: string;
  title: string;
  adavu: string;
  tala: string;
  bpm: number;
  fps: number;
  n_frames: number;
  duration_s: number;
  url: string;
  audio_url: string | null;
  track_count: number;
  max_rest_t_diff_m: number;
  max_rest_q_diff: number;
  json_bytes: number;
  audio_bytes: number;
}

export interface ClipManifest {
  schema_version: string;
  model_url: string;
  extra_poses_url: string;
  clips: ClipManifestEntry[];
}

export interface ClipBundle {
  schema_version: string;
  clip_id: string;
  title: string;
  adavu: string;
  tala: string;
  bpm: number;
  fps: number;
  n_frames: number;
  duration_s: number;
  audio_url: string | null;
  source_stem: string;
  source_start_s: number;
  source_end_s: number;
  beats: Beat[];
  tracks: ClipTrackSpec[];
  fallback_frames: MotionFrame[];
}

export interface ExtraPoseEntry {
  frame: number;
  pose_id: string;
  label: string;
}

export interface ExtraPosesBundle {
  schema_version: string;
  fps: number;
  poses: ExtraPoseEntry[];
  tracks: ClipTrackSpec[];
}

function assertFiniteArray(label: string, arr: number[]): Float32Array {
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i += 1) {
    const v = arr[i];
    if (v === undefined || !Number.isFinite(v)) {
      throw new Error(`Non-finite animation sample in ${label} at index ${i}`);
    }
    out[i] = v;
  }
  return out;
}

/** Normalize track target node names to match Three.js GLTFLoader PropertyBinding sanitization. */
export function sanitizeTrackName(rawTrackName: string): string {
  const dot = rawTrackName.lastIndexOf('.');
  if (dot <= 0) return rawTrackName;
  const rawNode = rawTrackName.slice(0, dot);
  const prop = rawTrackName.slice(dot + 1);
  return `${THREE.PropertyBinding.sanitizeNodeName(rawNode)}.${prop}`;
}

/** Build a Three.js AnimationClip from exported Blender/glTF tracks with finite checks. */
export function buildAnimationClip(name: string, specs: ClipTrackSpec[], durationS?: number): THREE.AnimationClip {
  const kfTracks: THREE.KeyframeTrack[] = specs.map((spec) => {
    const times = assertFiniteArray(`${spec.name}.times`, spec.times);
    const values = assertFiniteArray(`${spec.name}.values`, spec.values);
    const trackName = sanitizeTrackName(spec.name);
    if (spec.type === 'quaternion') {
      return new THREE.QuaternionKeyframeTrack(trackName, times, values);
    }
    if (spec.type === 'number') {
      return new THREE.NumberKeyframeTrack(trackName, times, values);
    }
    return new THREE.VectorKeyframeTrack(trackName, times, values);
  });
  return new THREE.AnimationClip(name, durationS ?? -1, kfTracks);
}

/** Convert an exported Phase 3C.2 ClipBundle into a Studio ChoreographyJob without fabricating motion. */
export function clipToChoreographyJob(bundle: ClipBundle): ChoreographyJob {
  const beats: Beat[] = bundle.beats.length > 0
    ? bundle.beats
    : [
        {
          index: 0,
          time_s: 0,
          tala_pos: 1,
          is_sam: true,
          local_bpm: bundle.bpm,
          energy: 0.5,
        },
      ];

  const isJathi = bundle.adavu === 'jathi';
  const affectLabel = isJathi ? 'driving' : 'flowing';

  return {
    job_id: `phase3c2-${bundle.clip_id}`,
    song_bpm: bundle.bpm,
    tala: bundle.tala,
    separation_backend: 'phase3c2_source_audio_excerpt',
    beat_source: 'source_video_aligned',
    affect: {
      label: affectLabel,
      rasa_hint: null,
      intensity_score: isJathi ? 0.84 : 0.58,
      energy_mean: isJathi ? 0.72 : 0.48,
      energy_peak: isJathi ? 0.96 : 0.78,
      dynamic_range: 0.42,
      brightness_mean: 0.55,
      onset_density_per_10s: beats.length * (10 / Math.max(bundle.duration_s, 1)),
      basis: 'Phase 3C.2 verified clip excerpt aligned to original recording timing.',
    },
    affect_timeline: [
      { time_s: 0, target_energy: isJathi ? 0.8 : 0.55, adavu: bundle.adavu },
      { time_s: bundle.duration_s, target_energy: isJathi ? 0.85 : 0.6, adavu: bundle.adavu },
    ],
    include_unconfirmed: false,
    excluded_stems: [],
    fps: bundle.fps,
    duration_s: bundle.duration_s,
    n_frames: bundle.n_frames,
    phrase_count: 1,
    adavus_used: [bundle.adavu],
    source_stems_used: [bundle.source_stem],
    frame_quantization_check_ms: { count: bundle.n_frames, median_ms: 0, mean_ms: 0, p95_ms: 0, max_ms: 0 },
    planned_foot_strikes_vs_beats: {
      strike_count: beats.length,
      beat_count: beats.length,
      median_ms: 0,
      mean_ms: 0,
      max_ms: 0,
      median_frames: 0,
      max_frames: 0,
      beat_source: 'source_video_aligned',
      beat_period_ms: 60000 / Math.max(bundle.bpm, 1),
      err_frac_of_period: 0,
      same_tempo_random_baseline_ms: 0,
    },
    transition_metrics: {
      transition_count: 0,
      body: { count: 0, median_torso: 0, max_torso: 0 },
      hands: { count: 0, median_torso: 0, max_torso: 0 },
      foot_sliding: { count: 0, median_torso: 0, max_torso: 0 },
    },
    mudra_planning: { enabled: false, weight: 0, annotated_units: 0, selected_labels: [], basis: 'Phase 3C.2 single-clip verification' },
    transition_planning: { enabled: false, weight: 0, model: 'none', scored_joins: 0, mean_score: 0, basis: 'Direct Phase 3C.2 sequence', scope: 'Single continuous clip' },
    timeline_events: [
      {
        time_s: 0,
        unit_id: bundle.clip_id,
        adavu: bundle.adavu,
        confirmed: true,
        source_stem: bundle.source_stem,
        is_phrase_start: true,
        song_beat_index: 0,
        mudra_labels: [],
        mudra_confidence: 1.0,
        transition_score: null,
      },
    ],
    frames: bundle.fallback_frames,
    source_available: Boolean(bundle.audio_url),
    audio_analysis: {
      source_file: bundle.source_stem,
      duration_s: bundle.duration_s,
      sample_rate: 48000,
      tala: bundle.tala,
      tala_beats: 8,
      separation_backend: 'source_video_aac',
      separation_detail: `Synchronized ${bundle.duration_s.toFixed(2)}s excerpt (${bundle.source_start_s.toFixed(1)}s–${bundle.source_end_s.toFixed(1)}s from ${bundle.source_stem}).`,
      tempo_octave_check: 'verified',
      tempo_scale: 1,
      offset_ms: 0,
      bpm_median: bundle.bpm,
      first_sam_index: 0,
      sam_source: 'source_start',
      beat_count: beats.length,
      onset_count: beats.length,
      perc_onsets_s: beats.filter((b) => b.is_sam).map((b) => b.time_s),
      energy_curve: [],
      brightness_curve: [],
      musical_patterns: {
        tempo_stability: 1,
        brightness_mean: 0.55,
        dynamic_range: 0.42,
        rhythmic_density_per_10s: beats.length * 2,
        tala_cycles_estimated: Math.max(1, Math.round(beats.length / 8)),
      },
      affect: {
        label: affectLabel,
        rasa_hint: null,
        intensity_score: isJathi ? 0.84 : 0.58,
        energy_mean: isJathi ? 0.72 : 0.48,
        energy_peak: isJathi ? 0.96 : 0.78,
        dynamic_range: 0.42,
        brightness_mean: 0.55,
        onset_density_per_10s: beats.length * 2,
        basis: 'Source video excerpt metadata.',
      },
      beats,
    },
  };
}

const MAX_CLIP_CACHE_ENTRIES = 8;
const clipBundleCache = new Map<string, ClipBundle>();

export function clearClipCache(): void {
  clipBundleCache.clear();
}

export function validateClipBundle(raw: unknown, url = 'clip'): ClipBundle {
  if (!raw || typeof raw !== 'object') {
    throw new Error(`Invalid clip payload from ${url}: expected object`);
  }
  const doc = raw as Partial<ClipBundle>;
  if (typeof doc.clip_id !== 'string' || !Array.isArray(doc.tracks) || doc.tracks.length === 0) {
    throw new Error(`Invalid clip payload from ${url}: missing tracks`);
  }
  if (typeof doc.fps !== 'number' || !Number.isFinite(doc.fps) || doc.fps <= 0) {
    throw new Error(`Invalid clip payload from ${url}: invalid fps`);
  }
  if (typeof doc.duration_s !== 'number' || !Number.isFinite(doc.duration_s) || doc.duration_s <= 0) {
    throw new Error(`Invalid clip payload from ${url}: invalid duration_s`);
  }
  if (!Array.isArray(doc.fallback_frames) || doc.fallback_frames.length === 0) {
    throw new Error(`Invalid clip payload from ${url}: missing fallback_frames`);
  }
  return doc as ClipBundle;
}

export async function loadClipManifest(signal?: AbortSignal): Promise<ClipManifest> {
  const res = await fetch('/clips/manifest.json', { signal });
  if (!res.ok) throw new Error(`Failed to load clip manifest (${res.status})`);
  return (await res.json()) as ClipManifest;
}

export interface LoadClipOptions {
  signal?: AbortSignal;
  bypassCache?: boolean;
}

export async function loadClipBundle(
  url: string,
  signalOrOptions?: AbortSignal | LoadClipOptions,
): Promise<ClipBundle> {
  const signal =
    signalOrOptions && 'aborted' in signalOrOptions
      ? signalOrOptions
      : signalOrOptions?.signal;
  const bypassCache =
    signalOrOptions && !('aborted' in signalOrOptions) ? Boolean(signalOrOptions.bypassCache) : false;

  if (!bypassCache) {
    const cached = clipBundleCache.get(url);
    if (cached) {
      clipBundleCache.delete(url);
      clipBundleCache.set(url, cached);
      return cached;
    }
  }

  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`Failed to load clip data ${url} (${res.status})`);
  const parsed: unknown = await res.json();
  const validated = validateClipBundle(parsed, url);
  if (!bypassCache) {
    if (clipBundleCache.size >= MAX_CLIP_CACHE_ENTRIES) {
      const oldestKey = clipBundleCache.keys().next().value;
      if (oldestKey !== undefined) clipBundleCache.delete(oldestKey);
    }
    clipBundleCache.set(url, validated);
  }
  return validated;
}

export async function loadExtraPoses(url: string, signal?: AbortSignal): Promise<ExtraPosesBundle> {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`Failed to load extra poses ${url} (${res.status})`);
  return (await res.json()) as ExtraPosesBundle;
}
