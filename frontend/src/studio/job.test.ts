import { describe, expect, it } from 'vitest';
import type {
  Beat,
  ChoreographyJob,
  MotionFrame,
  TimelineEvent,
} from '@/lib/types';
import {
  beatAt,
  beatPulseAt,
  buildSegments,
  playbackDuration,
  durationModeSeconds,
  estimateHandDepthScale,
  findFrameAtTime,
  onsetPulseAt,
  segmentIndexAt,
  talaPositionLabel,
} from './job';

function frame(t: number, overrides: Partial<MotionFrame> = {}): MotionFrame {
  return {
    t,
    pose_world: [
      [0, 0, 0],
      [2, 2, 2],
    ],
    travel_x: 0,
    jump_y: 0,
    foot_l_y: 0,
    foot_r_y: 0,
    adavu: 'Nattadavu',
    source_stem: 'nattadavu-1',
    confirmed: true,
    f: Math.round(t * 30),
    ...overrides,
  };
}

function timelineEvent(time: number, adavu: string): TimelineEvent {
  return {
    time_s: time,
    unit_id: `${adavu}-unit`,
    adavu,
    confirmed: true,
    source_stem: `${adavu}-stem`,
    is_phrase_start: true,
    song_beat_index: 0,
    mudra_labels: ['Pataka'],
    mudra_confidence: 0.8,
    transition_score: 0.9,
  };
}

function beat(time: number, talaPos = 1): Beat {
  return {
    index: 0,
    time_s: time,
    tala_pos: talaPos,
    is_sam: talaPos === 1,
    local_bpm: 100,
    energy: 0.5,
  };
}

describe('findFrameAtTime', () => {
  it('returns null when there is no recorded motion', () => {
    expect(findFrameAtTime([], 1)).toBeNull();
  });

  it('clamps time before the first frame and keeps recorded joints', () => {
    const first = frame(1, { travel_x: 4 });
    const result = findFrameAtTime([first, frame(2)], 0.2);
    expect(result?.t).toBe(0.2);
    expect(result?.travel_x).toBe(4);
    expect(result?.pose_world).toEqual(first.pose_world);
  });

  it('returns the last frame at or after its timestamp', () => {
    const result = findFrameAtTime([frame(0), frame(1, { jump_y: 0.3 })], 5);
    expect(result?.t).toBe(5);
    expect(result?.jump_y).toBe(0.3);
  });

  it('interpolates recorded joints, hands, and root motion between frames', () => {
    const a = frame(0, {
      pose_world: [
        [0, 0, 0],
        [1, 1, 1],
      ],
      left_hand_rel: [[0, 0, 0]],
      travel_x: 0,
      f: 0,
    });
    const b = frame(1, {
      pose_world: [
        [2, 2, 2],
        [3, 3, 3],
      ],
      left_hand_rel: [[2, 2, 2]],
      travel_x: 1,
      f: 30,
    });

    const result = findFrameAtTime([a, b], 0.5);
    expect(result?.t).toBe(0.5);
    expect(result?.pose_world).toEqual([
      [1, 1, 1],
      [2, 2, 2],
    ]);
    expect(result?.left_hand_rel).toEqual([[1, 1, 1]]);
    expect(result?.travel_x).toBeCloseTo(0.5);
    expect(result?.f).toBe(15);
  });

  it('keeps the earlier joint list when the two frames disagree in shape', () => {
    const a = frame(0, {
      pose_world: [
        [0, 0, 0],
        [1, 1, 1],
      ],
    });
    const b = frame(1, { pose_world: [[5, 5, 5]] });

    const result = findFrameAtTime([a, b], 0.5);
    expect(result?.pose_world).toEqual(a.pose_world);
  });
});

describe('buildSegments', () => {
  const job = (events: TimelineEvent[], duration: number) =>
    ({
      timeline_events: events,
      duration_s: duration,
      audio_analysis: { duration_s: duration },
    }) as unknown as ChoreographyJob;

  it('retains the song tail without extending fixed-duration recorded clips', () => {
    const song = job([timelineEvent(0.5, 'Natta')], 7);
    song.audio_analysis.duration_s = 8;
    expect(playbackDuration(song)).toBe(8);
    expect(buildSegments(song)[0]?.end).toBe(8);
    expect(playbackDuration({ ...song, beat_source: 'source_video_aligned' })).toBe(7);
  });

  it('sorts events and ends each phrase at the next phrase', () => {
    const segments = buildSegments(
      job([timelineEvent(4, 'Theerumanam'), timelineEvent(1, 'Natta')], 10),
    );

    expect(segments.map((segment) => segment.adavu)).toEqual(['Natta', 'Theerumanam']);
    expect(segments[0]?.start).toBe(1);
    expect(segments[0]?.end).toBe(4);
    expect(segments[1]?.end).toBe(10);
    expect(segments[0]?.event.source_stem).toBe('Natta-stem');
  });

  it('gives the trailing phrase a one-second span past the audio end', () => {
    const segments = buildSegments(job([timelineEvent(12, 'Natta')], 10));
    expect(segments[0]?.end).toBe(13);
  });

  it('groups beat-level steps under their phrase starts', () => {
    const steps = [
      { ...timelineEvent(1, 'Natta'), is_phrase_start: true },
      { ...timelineEvent(1.6, 'Natta'), is_phrase_start: false },
      { ...timelineEvent(2.2, 'Natta'), is_phrase_start: false },
      { ...timelineEvent(4, 'Thattu'), is_phrase_start: true },
      { ...timelineEvent(4.6, 'Thattu'), is_phrase_start: false },
    ];
    const segments = buildSegments(job(steps, 8));

    expect(segments).toHaveLength(2);
    expect(segments.map((segment) => segment.adavu)).toEqual(['Natta', 'Thattu']);
    expect(segments[0]?.end).toBe(4);
    expect(segments[1]?.end).toBe(8);
  });

  it('falls back to every event when no phrase markers exist', () => {
    const events = [
      { ...timelineEvent(1, 'Natta'), is_phrase_start: false },
      { ...timelineEvent(3, 'Thattu'), is_phrase_start: false },
    ];
    expect(buildSegments(job(events, 6))).toHaveLength(2);
  });

  it('returns no segments without timeline events', () => {
    expect(buildSegments(job([], 10))).toEqual([]);
  });
});

describe('segmentIndexAt', () => {
  const job = {
    timeline_events: [timelineEvent(1, 'Natta'), timelineEvent(3, 'Thattu')],
    duration_s: 6,
    audio_analysis: { duration_s: 6 },
  } as unknown as ChoreographyJob;
  const segments = buildSegments(job);

  it('finds the active phrase with a small tolerance', () => {
    expect(segmentIndexAt(segments, 0)).toBe(-1);
    expect(segmentIndexAt(segments, 1.01)).toBe(0);
    expect(segmentIndexAt(segments, 3)).toBe(1);
    expect(segmentIndexAt(segments, 5.9)).toBe(1);
  });

  it('returns -1 for an empty programme', () => {
    expect(segmentIndexAt([], 2)).toBe(-1);
  });
});

describe('beat and onset pulses', () => {
  it('reports the most recent beat and its sam position', () => {
    const beats = [beat(0.5, 1), beat(1.5, 3)];
    expect(beatAt(beats, 1.2)?.time_s).toBe(0.5);
    expect(talaPositionLabel(beatAt(beats, 1.6), 8)).toBe('3 / 8');
    expect(talaPositionLabel(null, 8)).toBe('—');
  });

  it('decays the beat pulse over 380 ms and ignores the future', () => {
    const beats = [beat(1)];
    expect(beatPulseAt(beats, 0.9)).toBe(0);
    expect(beatPulseAt(beats, 1)).toBe(1);
    expect(beatPulseAt(beats, 1.19)).toBeCloseTo(0.5);
    expect(beatPulseAt(beats, 1.4)).toBe(0);
  });

  it('decays the onset pulse over 220 ms', () => {
    expect(onsetPulseAt([2], 1.9)).toBe(0);
    expect(onsetPulseAt([2], 2)).toBe(1);
    expect(onsetPulseAt([2], 2.11)).toBeCloseTo(0.5);
    expect(onsetPulseAt([2], 2.3)).toBe(0);
  });
});

describe('estimateHandDepthScale', () => {
  const hand = (extent: number) => {
    const points: number[][] = [];
    for (let i = 0; i < 21; i += 1) {
      points.push([i % 2 === 0 ? 0 : extent, 0, i === 20 ? extent : 0]);
    }
    return points;
  };

  it('normalises hand depth so it never dominates the in-plane extent', () => {
    const scale = estimateHandDepthScale([
      frame(0, { left_hand_rel: hand(1), right_hand_rel: hand(1) }),
    ]);
    expect(scale).toBeCloseTo(1);
  });

  it('falls back to 1 when hands are missing', () => {
    expect(estimateHandDepthScale([frame(0)])).toBe(1);
    expect(estimateHandDepthScale([])).toBe(1);
  });
});

describe('durationModeSeconds', () => {
  it('maps the excerpt choices to real seconds', () => {
    expect(durationModeSeconds('full')).toBeNull();
    expect(durationModeSeconds('15')).toBe(15);
    expect(durationModeSeconds('60')).toBe(60);
  });
});
