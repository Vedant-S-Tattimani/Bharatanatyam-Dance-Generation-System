import type {
  Beat,
  ChoreographyJob,
  MotionFrame,
  PhraseSegment,
} from '@/lib/types';
import { clamp } from '@/lib/format';
import rawIdle from './idle-frame.json';

/** A recorded resting pose from the dataset, used before a job exists. Never a synthesised pose. */
export function idleFrame(): MotionFrame {
  return {
    t: 0,
    pose_world: rawIdle.pose_world,
    left_hand_rel: rawIdle.left_hand_rel,
    right_hand_rel: rawIdle.right_hand_rel,
    travel_x: Number(rawIdle.travel_x) || 0,
    jump_y: Number(rawIdle.jump_y) || 0,
    foot_l_y: Number(rawIdle.foot_l_y) || 0,
    foot_r_y: Number(rawIdle.foot_r_y) || 0,
    adavu: rawIdle.adavu || 'Resting pose',
    source_stem: 'recorded idle pose',
    confirmed: true,
    f: 0,
  };
}

function interpolatePointList(
  a: number[][] | null | undefined,
  b: number[][] | null | undefined,
  alpha: number,
): number[][] | null {
  if (!Array.isArray(a) && !Array.isArray(b)) return null;
  if (!Array.isArray(a)) return b ?? null;
  if (!Array.isArray(b) || a.length !== b.length) return a;
  const out: number[][] = new Array(a.length);
  for (let i = 0; i < a.length; i += 1) {
    const p = a[i];
    const q = b[i];
    if (!p || !q || p.length < 3 || q.length < 3) {
      out[i] = p ?? q ?? [0, 0, 0];
      continue;
    }
    out[i] = [
      (p[0] ?? 0) + ((q[0] ?? 0) - (p[0] ?? 0)) * alpha,
      (p[1] ?? 0) + ((q[1] ?? 0) - (p[1] ?? 0)) * alpha,
      (p[2] ?? 0) + ((q[2] ?? 0) - (p[2] ?? 0)) * alpha,
    ];
  }
  return out;
}

function interpolateNumbers(
  a: number[] | null | undefined,
  b: number[] | null | undefined,
  alpha: number,
): number[] | null {
  if (!Array.isArray(a) && !Array.isArray(b)) return null;
  if (!Array.isArray(a)) return b ?? null;
  if (!Array.isArray(b) || a.length !== b.length) return a;
  return a.map((value, index) => value + ((b[index] ?? value) - value) * alpha);
}

function frameIndexAt(frames: MotionFrame[], time: number): number {
  let low = 0;
  let high = frames.length - 1;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    const frame = frames[mid];
    if (frame && frame.t <= time) low = mid;
    else high = mid - 1;
  }
  return low;
}

/** Interpolate recorded frames to an arbitrary playback time. Returns null when there is no motion. */
export function findFrameAtTime(frames: MotionFrame[], time: number): MotionFrame | null {
  if (frames.length === 0) return null;
  const first = frames[0];
  if (!first) return null;
  if (time <= first.t) return { ...first, t: Math.max(0, time) };

  const last = frames[frames.length - 1];
  if (!last) return first;
  if (time >= last.t) return { ...last, t: time };

  const i0 = frameIndexAt(frames, time);
  const a = frames[i0];
  const b = frames[Math.min(frames.length - 1, i0 + 1)];
  if (!a) return null;
  if (!b || b === a) return { ...a, t: time };

  const span = b.t - a.t;
  const alpha = span > 1e-6 ? clamp((time - a.t) / span, 0, 1) : 0;
  if (alpha < 0.02) return { ...a, t: time };

  return {
    ...a,
    t: time,
    pose_world: interpolatePointList(a.pose_world, b.pose_world, alpha) ?? a.pose_world,
    left_hand_rel: interpolatePointList(a.left_hand_rel, b.left_hand_rel, alpha),
    right_hand_rel: interpolatePointList(a.right_hand_rel, b.right_hand_rel, alpha),
    face_expr: interpolateNumbers(a.face_expr, b.face_expr, alpha),
    face_arkit: interpolateNumbers(a.face_arkit, b.face_arkit, alpha),
    travel_x: a.travel_x + (b.travel_x - a.travel_x) * alpha,
    jump_y: a.jump_y + (b.jump_y - a.jump_y) * alpha,
    foot_l_y: a.foot_l_y + (b.foot_l_y - a.foot_l_y) * alpha,
    foot_r_y: a.foot_r_y + (b.foot_r_y - a.foot_r_y) * alpha,
    f: Math.round(a.f + (b.f - a.f) * alpha),
  };
}

/**
 * One depth scale per job, matching the original studio: normalise MediaPipe hand z so its
 * extent never dominates the hand's in-plane extent. A single constant keeps wrist roll stable.
 */
export function estimateHandDepthScale(frames: MotionFrame[]): number {
  const ratios: number[] = [];
  for (const frame of frames) {
    for (const key of ['left_hand_rel', 'right_hand_rel'] as const) {
      const points = frame[key];
      if (!Array.isArray(points) || points.length < 21) continue;
      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      let minZ = Infinity;
      let maxZ = -Infinity;
      for (const point of points) {
        const x = Number(point?.[0]) || 0;
        const y = Number(point?.[1]) || 0;
        const z = Number(point?.[2]) || 0;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (z < minZ) minZ = z;
        if (z > maxZ) maxZ = z;
      }
      const xy = Math.max(maxX - minX, maxY - minY);
      const z = maxZ - minZ;
      if (xy > 1e-4 && z > 1e-4) ratios.push(xy / z);
    }
  }
  if (ratios.length === 0) return 1;
  ratios.sort((a, b) => a - b);
  const median = ratios[Math.floor(ratios.length / 2)] ?? 1;
  return clamp(median, 0.05, 1);
}

/** Landmark timestamps are absolute in the upload. Hold the endpoints outside the beat grid. */
export function playbackDuration(job: ChoreographyJob): number {
  const audioSeconds = Number(job.audio_analysis?.duration_s);
  if (job.beat_source !== 'source_video_aligned' && Number.isFinite(audioSeconds) && audioSeconds > 0) {
    return audioSeconds;
  }
  return Number(job.duration_s) || 0;
}

export function buildSegments(job: ChoreographyJob): PhraseSegment[] {
  // timeline_events holds one planned step per beat; is_phrase_start marks the
  // first step of each retrieved phrase. Grouping by that flag keeps the
  // timeline's phrase count equal to the engine's phrase_count. Jobs without
  // phrase markers fall back to every event so nothing is silently dropped.
  const starts = job.timeline_events.filter((event) => event.is_phrase_start);
  const source = starts.length > 0 ? starts : job.timeline_events;
  const events = [...source].sort((a, b) => a.time_s - b.time_s);
  const duration = playbackDuration(job);
  return events.map((event, index) => {
    const next = events[index + 1];
    const fallbackEnd = duration > event.time_s ? duration : event.time_s + 1;
    const end = next && next.time_s > event.time_s ? next.time_s : fallbackEnd;
    return {
      index,
      unitId: event.unit_id,
      adavu: event.adavu,
      sourceStem: event.source_stem,
      start: event.time_s,
      end,
      confirmed: event.confirmed,
      mudraLabels: event.mudra_labels ?? [],
      mudraConfidence: event.mudra_confidence,
      transitionScore: event.transition_score,
      event,
    };
  });
}

export function segmentIndexAt(segments: PhraseSegment[], time: number): number {
  if (segments.length === 0) return -1;
  let chosen = -1;
  for (let i = 0; i < segments.length; i += 1) {
    const segment = segments[i];
    if (segment && segment.start <= time + 0.02) chosen = i;
    else break;
  }
  return chosen;
}

function lastIndexAtOrBefore(times: number[], time: number): number {
  let low = 0;
  let high = times.length - 1;
  let found = -1;
  while (low <= high) {
    const mid = Math.floor((low + high) / 2);
    const value = times[mid];
    if (value != null && value <= time + 0.02) {
      found = mid;
      low = mid + 1;
    } else {
      high = mid - 1;
    }
  }
  return found;
}

export function beatPulseAt(beats: Beat[], time: number): number {
  if (beats.length === 0) return 0;
  const times = beats.map((beat) => beat.time_s);
  const index = lastIndexAtOrBefore(times, time);
  const beatTime = index >= 0 ? times[index] : undefined;
  if (beatTime == null) return 0;
  const delta = time - beatTime;
  return delta >= 0 && delta < 0.38 ? 1 - delta / 0.38 : 0;
}

export function onsetPulseAt(onsets: number[], time: number): number {
  if (onsets.length === 0) return 0;
  const index = lastIndexAtOrBefore(onsets, time);
  const onsetTime = index >= 0 ? onsets[index] : undefined;
  if (onsetTime == null) return 0;
  const delta = time - onsetTime;
  return delta >= 0 && delta < 0.22 ? 1 - delta / 0.22 : 0;
}

export function beatAt(beats: Beat[], time: number): Beat | null {
  if (beats.length === 0) return null;
  const times = beats.map((beat) => beat.time_s);
  const index = lastIndexAtOrBefore(times, time);
  return index >= 0 ? beats[index] ?? null : null;
}

export function talaPositionLabel(beat: Beat | null, talaBeats: number): string {
  if (!beat) return '—';
  const position = Number(beat.tala_pos);
  if (!Number.isFinite(position) || position < 1) return '—';
  return `${Math.round(position)} / ${talaBeats}`;
}

export function durationModeSeconds(mode: 'full' | '15' | '30' | '60'): number | null {
  return mode === 'full' ? null : Number(mode);
}
