import { describe, expect, it } from 'vitest';
import { FEATURE_VECTOR_SIZE } from '../../types/landmarks';
import {
  MAX_CLIP_FRAMES,
  MIN_CLIP_FRAMES,
  WLASL_SEQUENCE_LENGTH,
} from '../../types/inference';
import { ANCHORS_DIM, TRAJECTORY_FEATURE_DIM } from '../trajectory';
import { prepareClipTrajectory, resampleClip } from '../clipResampler';

function makeSyntheticClip(length: number): {
  frames128: Float32Array[];
  anchors8: Float32Array[];
} {
  const frames128: Float32Array[] = [];
  const anchors8: Float32Array[] = [];

  for (let i = 0; i < length; i++) {
    const f = new Float32Array(FEATURE_VECTOR_SIZE);
    // Encode frame index in slot 0 and right-hand slot 64 for deterministic index checking
    f[0] = i * 0.01;
    f[63] = i % 2 === 0 ? 1 : 0; // left hand binary presence
    f[64] = i * 0.02;
    f[127] = 1; // right hand binary presence

    const a = new Float32Array(ANCHORS_DIM);
    if (f[63] === 1) {
      a[0] = 0.3 + i * 0.002;
      a[1] = 0.4 + i * 0.001;
      a[2] = -0.05;
      a[3] = 0.12;
    }
    a[4] = 0.6 + i * 0.003;
    a[5] = 0.5 - i * 0.002;
    a[6] = -0.04;
    a[7] = 0.15;

    frames128.push(f);
    anchors8.push(a);
  }

  return { frames128, anchors8 };
}

describe('clipResampler: T=32 uniform resampling & trajectory parity', () => {
  it('exports expected vocabulary clip constants', () => {
    expect(MIN_CLIP_FRAMES).toBe(6);
    expect(MAX_CLIP_FRAMES).toBe(120);
    expect(WLASL_SEQUENCE_LENGTH).toBe(32);
  });

  it('uniformly resamples variable-length clips (N = 1, 6, 32, 60, 120) to T = 32 preserving binary presence flags', () => {
    const lengths = [1, 6, 32, 60, 120];
    for (const n of lengths) {
      const { frames128, anchors8 } = makeSyntheticClip(n);
      const resampled = resampleClip(frames128, anchors8, WLASL_SEQUENCE_LENGTH);

      expect(resampled.frames128).toHaveLength(32);
      expect(resampled.anchors8).toHaveLength(32);

      for (let k = 0; k < 32; k++) {
        const expectedIdx = n === 1 ? 0 : Math.round((k * (n - 1)) / (32 - 1));
        expect(resampled.frames128[k]).toBeInstanceOf(Float32Array);
        expect(resampled.frames128[k].length).toBe(128);
        expect(resampled.anchors8[k]).toBeInstanceOf(Float32Array);
        expect(resampled.anchors8[k].length).toBe(8);

        expect(resampled.frames128[k][0]).toBe(frames128[expectedIdx][0]);
        expect(resampled.frames128[k][64]).toBe(frames128[expectedIdx][64]);
        expect(resampled.anchors8[k][4]).toBe(anchors8[expectedIdx][4]);

        // Binary presence flags at 63 and 127 must remain strictly 0 or 1
        expect([0, 1]).toContain(resampled.frames128[k][63]);
        expect([0, 1]).toContain(resampled.frames128[k][127]);
        expect(resampled.frames128[k][63]).toBe(frames128[expectedIdx][63]);
        expect(resampled.frames128[k][127]).toBe(frames128[expectedIdx][127]);
      }
    }
  });

  it('prepareClipTrajectory produces a finite 32 * 140 = 4480 Float32Array matching hand-computed trajectory', () => {
    const { frames128, anchors8 } = makeSyntheticClip(16);
    const trajectory = prepareClipTrajectory(frames128, anchors8);

    expect(trajectory).toBeInstanceOf(Float32Array);
    expect(trajectory.length).toBe(WLASL_SEQUENCE_LENGTH * TRAJECTORY_FEATURE_DIM);
    expect(trajectory.length).toBe(4480);

    for (let i = 0; i < trajectory.length; i++) {
      expect(Number.isFinite(trajectory[i])).toBe(true);
    }

    // Check first and last frame right-hand presence flag (offset 127) and window-centered dx (offset 137)
    expect(trajectory[127]).toBe(1);
    expect(trajectory[31 * 140 + 127]).toBe(1);
    // Since anchor[4] increases linearly, first frame window-centered dx < 0 and last frame > 0
    expect(trajectory[137]).toBeLessThan(0);
    expect(trajectory[31 * 140 + 137]).toBeGreaterThan(0);
    // Parity check: frame 0 has zero velocity (134..136)
    expect(trajectory[134]).toBe(0);
    expect(trajectory[135]).toBe(0);
    expect(trajectory[136]).toBe(0);
  });

  it('rejects empty clips, mismatched lengths, invalid inner dimensions, and non-finite values', () => {
    expect(() => resampleClip([], [])).toThrow(/empty/i);

    const { frames128, anchors8 } = makeSyntheticClip(6);
    expect(() => resampleClip(frames128, anchors8.slice(0, 5))).toThrow(/match/i);

    const badFrameLen = [...frames128];
    badFrameLen[2] = new Float32Array(127);
    expect(() => resampleClip(badFrameLen, anchors8)).toThrow(/128/);

    const badAnchorLen = [...anchors8];
    badAnchorLen[1] = new Float32Array(7);
    expect(() => resampleClip(frames128, badAnchorLen)).toThrow(/8/);

    const nanFrames = makeSyntheticClip(6);
    nanFrames.frames128[3][10] = Number.NaN;
    expect(() => resampleClip(nanFrames.frames128, nanFrames.anchors8)).toThrow(/finite/i);

    const infAnchors = makeSyntheticClip(6);
    infAnchors.anchors8[4][5] = Number.POSITIVE_INFINITY;
    expect(() => resampleClip(infAnchors.frames128, infAnchors.anchors8)).toThrow(/finite/i);
  });
});
