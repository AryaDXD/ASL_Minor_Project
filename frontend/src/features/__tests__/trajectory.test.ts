import { describe, expect, it } from 'vitest';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { extractHandAnchors, normalizeFrame } from '../normalization';
import {
  ANCHORS_DIM,
  MOTION_FEATURES_PER_FRAME,
  TRAJECTORY_FEATURE_DIM,
  TRAJECTORY_WINDOW_SIZE,
  TrajectoryRingBuffer,
  buildTrajectoryTensor,
} from '../trajectory';
import { FEATURE_VECTOR_SIZE, type HandDetection } from '../../types/landmarks';

interface TrajectoryGoldenCase {
  name: string;
  description: string;
  frames: HandDetection[][];
  expected_anchors: number[];
  expected_trajectory: number[];
}

interface TrajectoryGoldenFixture {
  version: string;
  tolerance: number;
  window_size: number;
  feature_dim: number;
  anchors_dim: number;
  cases: TrajectoryGoldenCase[];
}

const fixturePath = path.resolve(__dirname, '../../../../tests/fixtures/trajectory_golden.json');
const golden: TrajectoryGoldenFixture = JSON.parse(fs.readFileSync(fixturePath, 'utf-8'));

function getCase(name: string): TrajectoryGoldenCase {
  const found = golden.cases.find((c) => c.name === name);
  if (!found) {
    throw new Error(`Golden trajectory case not found: ${name}`);
  }
  return found;
}

describe('trajectory: 140-float parity & ring buffer suite', () => {
  it('exposes locked trajectory constants', () => {
    expect(TRAJECTORY_WINDOW_SIZE).toBe(24);
    expect(MOTION_FEATURES_PER_FRAME).toBe(12);
    expect(TRAJECTORY_FEATURE_DIM).toBe(140);
    expect(ANCHORS_DIM).toBe(8);
  });

  it('matches Python 140-float trajectory and 8-float anchor golden fixtures within 1e-5', () => {
    expect(golden.tolerance).toBe(1e-5);

    for (const caseData of golden.cases) {
      expect(caseData.frames).toHaveLength(TRAJECTORY_WINDOW_SIZE);
      expect(caseData.expected_trajectory).toHaveLength(
        TRAJECTORY_WINDOW_SIZE * TRAJECTORY_FEATURE_DIM
      );

      const frames128 = caseData.frames.map((hands) => normalizeFrame(hands));
      const anchors8 = caseData.frames.map((hands) => extractHandAnchors(hands));

      // Verify extractHandAnchors parity
      for (let t = 0; t < TRAJECTORY_WINDOW_SIZE; t++) {
        expect(anchors8[t]).toBeInstanceOf(Float32Array);
        expect(anchors8[t].length).toBe(ANCHORS_DIM);
        for (let i = 0; i < ANCHORS_DIM; i++) {
          const expectedAnchor = caseData.expected_anchors[t * ANCHORS_DIM + i];
          expect(Math.abs(anchors8[t][i] - expectedAnchor)).toBeLessThanOrEqual(golden.tolerance);
        }
      }

      const trajectory = buildTrajectoryTensor(frames128, anchors8);
      expect(trajectory).toBeInstanceOf(Float32Array);
      expect(trajectory.length).toBe(TRAJECTORY_WINDOW_SIZE * TRAJECTORY_FEATURE_DIM);

      let maxDiff = 0;
      for (let i = 0; i < trajectory.length; i++) {
        expect(Number.isFinite(trajectory[i])).toBe(true);
        const diff = Math.abs(trajectory[i] - caseData.expected_trajectory[i]);
        if (diff > maxDiff) maxDiff = diff;
      }
      expect(maxDiff).toBeLessThanOrEqual(golden.tolerance);
    }
  });

  it('guards against NaN and Infinity inputs by substituting finite zeros', () => {
    const frame0 = new Float32Array(FEATURE_VECTOR_SIZE);
    frame0[127] = 1.0;
    frame0[64] = Number.NaN;

    const frame1 = new Float32Array(FEATURE_VECTOR_SIZE);
    frame1[127] = 1.0;
    frame1[65] = Number.POSITIVE_INFINITY;

    const anchor0 = new Float32Array([0, 0, 0, 0, 0.5, Number.NaN, 0.0, 0.15]);
    const anchor1 = new Float32Array([0, 0, 0, 0, Number.POSITIVE_INFINITY, 0.6, 0.0, 0.0]);

    const result = buildTrajectoryTensor([frame0, frame1], [anchor0, anchor1]);
    expect(result.length).toBe(2 * TRAJECTORY_FEATURE_DIM);
    for (let i = 0; i < result.length; i++) {
      expect(Number.isFinite(result[i])).toBe(true);
      expect(Number.isNaN(result[i])).toBe(false);
    }

    const badHandAnchors = extractHandAnchors([
      {
        handedness: 'Right',
        score: 0.95,
        landmarks: Array.from({ length: 21 }, () => ({
          x: Number.NaN,
          y: 0.5,
          z: Number.NEGATIVE_INFINITY,
        })),
      },
    ]);
    for (let i = 0; i < badHandAnchors.length; i++) {
      expect(Number.isFinite(badHandAnchors[i])).toBe(true);
    }
  });

  it('TrajectoryRingBuffer tracks activeCount, left-pads short prefixes, and flushes cleanly', () => {
    const zCase = getCase('canonical_right_z_zigzag');
    const frames128 = zCase.frames.map((h) => normalizeFrame(h));
    const anchors8 = zCase.frames.map((h) => extractHandAnchors(h));

    const ring = new TrajectoryRingBuffer(24, 400);
    expect(ring.getActiveCount()).toBe(0);

    const emptySeq = ring.toSequenceTensor();
    expect(emptySeq).toBeInstanceOf(Float32Array);
    expect(emptySeq.length).toBe(24 * 140);
    expect(emptySeq.every((v) => v === 0)).toBe(true);

    // Push 5 frames (t = 0..4) at 33ms cadence
    for (let i = 0; i < 5; i++) {
      ring.push(frames128[i], anchors8[i], 1000 + i * 33);
      expect(ring.getActiveCount()).toBe(i + 1);
    }

    // Left-padded sequence should duplicate frame 0 in slots 0..18 and hold frames 0..4 in 19..23
    const padded = ring.toSequenceTensor();
    expect(padded.length).toBe(24 * 140);
    const expectedPadded = buildTrajectoryTensor(
      [
        ...Array.from({ length: 19 }, () => frames128[0]),
        ...frames128.slice(0, 5),
      ],
      [
        ...Array.from({ length: 19 }, () => anchors8[0]),
        ...anchors8.slice(0, 5),
      ]
    );
    for (let i = 0; i < padded.length; i++) {
      expect(padded[i]).toBe(expectedPadded[i]);
    }
    // Padded prefix slots 0..19 should have zero Right velocity
    for (let t = 0; t <= 19; t++) {
      expect(padded[t * 140 + 134]).toBe(0);
      expect(padded[t * 140 + 135]).toBe(0);
      expect(padded[t * 140 + 136]).toBe(0);
    }

    // flush() resets activeCount and clears tensor output
    ring.flush();
    expect(ring.getActiveCount()).toBe(0);
    expect(ring.toSequenceTensor().every((v) => v === 0)).toBe(true);
  });

  it('TrajectoryRingBuffer wraps capacity and resets stale history after > 400ms gaps', () => {
    const jCase = getCase('canonical_right_j_curve');
    const frames128 = jCase.frames.map((h) => normalizeFrame(h));
    const anchors8 = jCase.frames.map((h) => extractHandAnchors(h));

    const ring = new TrajectoryRingBuffer(24, 400);

    // Push 24 frames with gap <= 400ms (exactly 400ms must NOT reset)
    ring.push(frames128[0], anchors8[0], 1000);
    ring.push(frames128[1], anchors8[1], 1400);
    expect(ring.getActiveCount()).toBe(2);

    // Gap > 400ms (1801 - 1400 = 401ms) must flush prior frames and retain only the new frame
    ring.push(frames128[2], anchors8[2], 1801);
    expect(ring.getActiveCount()).toBe(1);

    // Fill past capacity (push 29 more frames -> total 30 since reset)
    const extraFrames = [...frames128, ...frames128.slice(0, 6)];
    const extraAnchors = [...anchors8, ...anchors8.slice(0, 6)];
    ring.flush();
    for (let i = 0; i < 30; i++) {
      ring.push(extraFrames[i], extraAnchors[i], 2000 + i * 33);
    }
    expect(ring.getActiveCount()).toBe(24);

    // Output must match exact chronological last 24 frames (indices 6..29)
    const fullSeq = ring.toSequenceTensor();
    const expectedLast24 = buildTrajectoryTensor(
      extraFrames.slice(6, 30),
      extraAnchors.slice(6, 30)
    );
    for (let i = 0; i < fullSeq.length; i++) {
      expect(fullSeq[i]).toBe(expectedLast24[i]);
    }
  });
});
