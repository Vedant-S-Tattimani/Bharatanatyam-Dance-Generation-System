import { describe, expect, it, vi } from 'vitest';
import * as THREE from 'three';
import {
  buildAnimationClip,
  clearClipCache,
  clipToChoreographyJob,
  loadClipBundle,
  validateClipBundle,
  type ClipBundle,
} from './clipLoader';

const SAMPLE_BUNDLE: ClipBundle = {
  schema_version: '1.0',
  clip_id: '01_nattadavu_araimandi',
  title: 'Nattadavu Araimandi',
  adavu: 'nattadavu',
  tala: 'adi',
  bpm: 100,
  fps: 30,
  n_frames: 2,
  duration_s: 0.0333,
  audio_url: '/clips/01_nattadavu_araimandi.m4a',
  source_stem: 'Nattadavu1',
  source_start_s: 16,
  source_end_s: 20.9667,
  beats: [
    { index: 0, time_s: 0, tala_pos: 1, is_sam: true, local_bpm: 100, energy: 0.72 },
  ],
  tracks: [
    {
      name: 'DEF-spine.position',
      type: 'vector',
      times: [0, 0.0333],
      values: [0, 0.85, 0.02, 0.01, 0.84, 0.02],
    },
    {
      name: 'DEF-spine.quaternion',
      type: 'quaternion',
      times: [0, 0.0333],
      values: [0, 0, 0, 1, 0, 0, 0, 1],
    },
    {
      name: 'HumanBody_Production.morphTargetInfluences',
      type: 'number',
      times: [0, 0.0333],
      values: [0, 0, 0, 0, 0.5, 0.5, 0, 0],
    },
  ],
  fallback_frames: [
    {
      t: 0,
      f: 0,
      pose_world: Array.from({ length: 33 }, () => [0, 0, 0]),
      travel_x: 0,
      jump_y: 0,
      foot_l_y: 0,
      foot_r_y: 0,
      adavu: '01_nattadavu_araimandi',
      source_stem: 'Nattadavu1',
      confirmed: true,
    },
  ],
};

describe('clipLoader', () => {
  it('builds valid Vector, Quaternion, and Number AnimationClip tracks', () => {
    const clip = buildAnimationClip(SAMPLE_BUNDLE.clip_id, SAMPLE_BUNDLE.tracks, SAMPLE_BUNDLE.duration_s);
    expect(clip.name).toBe('01_nattadavu_araimandi');
    expect(clip.tracks).toHaveLength(3);
    expect(clip.tracks[0]).toBeInstanceOf(THREE.VectorKeyframeTrack);
    expect(clip.tracks[1]).toBeInstanceOf(THREE.QuaternionKeyframeTrack);
    expect(clip.tracks[2]).toBeInstanceOf(THREE.NumberKeyframeTrack);
  });

  it('sanitizes Blender dotted bone names to match GLTFLoader node names', () => {
    const clip = buildAnimationClip('sanitize-test', [
      { name: 'DEF-thigh.L.quaternion', type: 'quaternion', times: [0], values: [0, 0, 0, 1] },
      { name: 'DEF-upper_arm.L.001.position', type: 'vector', times: [0], values: [0, 0.1, 0] },
      { name: 'HumanBody_Production.morphTargetInfluences', type: 'number', times: [0], values: [0, 0, 0, 0] },
    ]);
    expect(clip.tracks.map((t) => t.name)).toEqual([
      'DEF-thighL.quaternion',
      'DEF-upper_armL001.position',
      'HumanBody_Production.morphTargetInfluences',
    ]);
  });

  it('rejects non-finite animation track values before touching bones', () => {
    expect(() =>
      buildAnimationClip('bad', [
        { name: 'DEF-spine.quaternion', type: 'quaternion', times: [0], values: [0, Number.NaN, 0, 1] },
      ]),
    ).toThrow(/Non-finite/);
  });

  it('maps a ClipBundle to a valid ChoreographyJob cleanly', () => {
    const job = clipToChoreographyJob(SAMPLE_BUNDLE);
    expect(job.job_id).toBe('phase3c2-01_nattadavu_araimandi');
    expect(job.fps).toBe(30);
    expect(job.source_available).toBe(true);
    expect(job.frames).toHaveLength(1);
    expect(job.audio_analysis.beats).toHaveLength(1);
  });

  it('rejects malformed clip payloads cleanly in validateClipBundle', () => {
    expect(() => validateClipBundle(null, '/clips/bad.json')).toThrow(/expected object/);
    expect(() => validateClipBundle({ clip_id: 'x', tracks: [] }, '/clips/bad.json')).toThrow(/missing tracks/);
    expect(() =>
      validateClipBundle({ clip_id: 'x', tracks: SAMPLE_BUNDLE.tracks, fps: 0, duration_s: 1 }, '/clips/bad.json'),
    ).toThrow(/invalid fps/);
    expect(() =>
      validateClipBundle({ clip_id: 'x', tracks: SAMPLE_BUNDLE.tracks, fps: 30, duration_s: -1 }, '/clips/bad.json'),
    ).toThrow(/invalid duration_s/);
    expect(() =>
      validateClipBundle(
        { clip_id: 'x', tracks: SAMPLE_BUNDLE.tracks, fps: 30, duration_s: 1, fallback_frames: [] },
        '/clips/bad.json',
      ),
    ).toThrow(/missing fallback_frames/);
  });

  it('caches validated clip bundles with bounded LRU eviction and bypassCache support', async () => {
    clearClipCache();
    const fetchSpy = vi.fn(async () => ({
      ok: true,
      status: 200,
      json: async () => SAMPLE_BUNDLE,
    }));
    vi.stubGlobal('fetch', fetchSpy);
    try {
      await loadClipBundle('/clips/01.json');
      await loadClipBundle('/clips/01.json');
      expect(fetchSpy).toHaveBeenCalledTimes(1);

      await loadClipBundle('/clips/01.json', { bypassCache: true });
      expect(fetchSpy).toHaveBeenCalledTimes(2);

      // Fill beyond LRU capacity (8) so the oldest entry is evicted deterministically.
      for (let i = 2; i <= 10; i += 1) {
        await loadClipBundle(`/clips/0${i}.json`);
      }
      expect(fetchSpy).toHaveBeenCalledTimes(11);
      await loadClipBundle('/clips/02.json');
      expect(fetchSpy).toHaveBeenCalledTimes(12);
    } finally {
      clearClipCache();
      vi.unstubAllGlobals();
    }
  });
});

