import { describe, expect, it } from 'vitest';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { normalizeFrame } from '../normalization';
import {
  FEATURE_VECTOR_SIZE,
  FLOATS_PER_HAND,
  type HandDetection,
} from '../../types/landmarks';

interface GoldenCase {
  name: string;
  description: string;
  input: HandDetection[];
  expected_output: number[];
}

interface GoldenFixture {
  version: string;
  tolerance: number;
  cases: GoldenCase[];
}

const fixturePath = path.resolve(__dirname, '../../../../tests/fixtures/normalization_golden.json');
const rawData = fs.readFileSync(fixturePath, 'utf-8');
const golden: GoldenFixture = JSON.parse(rawData);

function getCase(name: string): GoldenCase {
  const found = golden.cases.find((c) => c.name === name);
  if (!found) {
    throw new Error(`Test case ${name} not found in golden fixtures`);
  }
  return found;
}

describe('normalization parity suite', () => {
  it('canonical right hand parity against Python reference', () => {
    const caseData = getCase('canonical_right_hand');
    const tensor = normalizeFrame(caseData.input);

    expect(tensor).toBeInstanceOf(Float32Array);
    expect(tensor.length).toBe(FEATURE_VECTOR_SIZE);

    // Slot 0 (Left hand) must be completely zeroed
    for (let i = 0; i < FLOATS_PER_HAND; i++) {
      expect(tensor[i]).toBe(0.0);
    }

    // Slot 1 (Right hand) presence flag must be 1.0
    expect(tensor[127]).toBe(1.0);

    // Wrist at origin (0, 0, 0)
    expect(tensor[64]).toBe(0.0);
    expect(tensor[65]).toBe(0.0);
    expect(tensor[66]).toBe(0.0);

    // Palm MCP (P9) normalized distance should be 1.0
    const p9Dist = Math.sqrt(tensor[91] * tensor[91] + tensor[92] * tensor[92] + tensor[93] * tensor[93]);
    expect(p9Dist).toBeCloseTo(1.0, 4);

    // Numerical parity against golden expected output <= 1e-5 tolerance
    for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
      const diff = Math.abs(tensor[i] - caseData.expected_output[i]);
      expect(diff).toBeLessThanOrEqual(golden.tolerance);
    }
  });

  it('single left hand slot mapping and presence flag', () => {
    const caseData = getCase('single_left_hand');
    const tensor = normalizeFrame(caseData.input);

    // Slot 0 (Left hand) presence flag at index 63 must be 1.0
    expect(tensor[63]).toBe(1.0);
    expect(tensor[0]).toBe(0.0);
    expect(tensor[1]).toBe(0.0);
    expect(tensor[2]).toBe(0.0);

    // Slot 1 (Right hand) must be completely zeroed
    for (let i = FLOATS_PER_HAND; i < FEATURE_VECTOR_SIZE; i++) {
      expect(tensor[i]).toBe(0.0);
    }
    expect(tensor[127]).toBe(0.0);
  });

  it('two hands simultaneous slot mapping', () => {
    const caseData = getCase('two_hands');
    const tensor = normalizeFrame(caseData.input);

    // Both presence flags must be 1.0
    expect(tensor[63]).toBe(1.0);
    expect(tensor[127]).toBe(1.0);

    // Both wrists at origin
    expect(tensor[0]).toBe(0.0);
    expect(tensor[1]).toBe(0.0);
    expect(tensor[2]).toBe(0.0);
    expect(tensor[64]).toBe(0.0);
    expect(tensor[65]).toBe(0.0);
    expect(tensor[66]).toBe(0.0);
  });

  it('zero hands complete zero tensor', () => {
    const caseData = getCase('zero_hands');
    const tensor = normalizeFrame(caseData.input);

    expect(tensor.length).toBe(FEATURE_VECTOR_SIZE);
    for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
      expect(tensor[i]).toBe(0.0);
    }
    expect(tensor[63]).toBe(0.0);
    expect(tensor[127]).toBe(0.0);
  });

  it('clenched fist rigid palm scaling', () => {
    const caseData = getCase('clenched_fist');
    const tensor = normalizeFrame(caseData.input);

    const p9Dist = Math.sqrt(tensor[91] * tensor[91] + tensor[92] * tensor[92] + tensor[93] * tensor[93]);
    expect(p9Dist).toBeCloseTo(1.0, 4);
  });

  it('scale extremes invariance between distant and near hands', () => {
    const distantData = getCase('scale_extreme_distant');
    const nearData = getCase('scale_extreme_near');

    const distantTensor = normalizeFrame(distantData.input);
    const nearTensor = normalizeFrame(nearData.input);

    for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
      const diff = Math.abs(distantTensor[i] - nearTensor[i]);
      expect(diff).toBeLessThanOrEqual(1e-4);
    }
  });

  it('degenerate zero palm finite output without NaN or Inf', () => {
    const caseData = getCase('degenerate_zero_palm');
    const tensor = normalizeFrame(caseData.input);

    for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
      expect(Number.isFinite(tensor[i])).toBe(true);
      expect(Number.isNaN(tensor[i])).toBe(false);
    }
    expect(tensor[127]).toBe(1.0);
  });

  it('duplicate handedness best score selection', () => {
    const caseData = getCase('duplicate_handedness_best_selection');
    const canonicalData = getCase('canonical_right_hand');

    const tensor = normalizeFrame(caseData.input);
    const canonicalTensor = normalizeFrame(canonicalData.input);

    for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
      expect(tensor[i]).toBe(canonicalTensor[i]);
    }
  });

  it('all golden cases normalization parity within 1e-5 tolerance', () => {
    for (const caseData of golden.cases) {
      const tensor = normalizeFrame(caseData.input);

      expect(tensor).toBeInstanceOf(Float32Array);
      expect(tensor.length).toBe(FEATURE_VECTOR_SIZE);

      // Verify no NaNs or Infs (T-01-02)
      for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
        expect(Number.isFinite(tensor[i])).toBe(true);
        expect(Number.isNaN(tensor[i])).toBe(false);
      }

      // Parity check against expected output
      for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
        const diff = Math.abs(tensor[i] - caseData.expected_output[i]);
        expect(diff).toBeLessThanOrEqual(golden.tolerance);
      }
    }
  });

  it('sanitizes NaN and Infinity landmark coordinates to 0 (WR-03, T-03-15)', () => {
    const canonical = getCase('canonical_right_hand');
    const badHand: HandDetection = {
      handedness: 'Right',
      score: 0.99,
      landmarks: canonical.input[0].landmarks.map((pt, idx) => {
        if (idx === 1) {
          return { x: Number.NaN, y: Number.POSITIVE_INFINITY, z: Number.NEGATIVE_INFINITY };
        }
        return { ...pt };
      }),
    };

    const tensor = normalizeFrame([badHand]);
    for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
      expect(Number.isFinite(tensor[i])).toBe(true);
    }
    // Landmark 1 in Right slot (offset 64 + 3..5) must be sanitized to 0
    expect(tensor[64 + 3]).toBe(0);
    expect(tensor[64 + 4]).toBe(0);
    expect(tensor[64 + 5]).toBe(0);
    // Presence flag remains 1.0
    expect(tensor[127]).toBe(1.0);

    // Also test non-finite p0/p9 (dPalm becomes NaN)
    const badPalmHand: HandDetection = {
      handedness: 'Right',
      score: 0.99,
      landmarks: canonical.input[0].landmarks.map((pt, idx) =>
        idx === 0 ? { x: Number.NaN, y: pt.y, z: pt.z } : { ...pt }
      ),
    };
    const badPalmTensor = normalizeFrame([badPalmHand]);
    for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
      expect(Number.isFinite(badPalmTensor[i])).toBe(true);
    }
    expect(badPalmTensor[127]).toBe(1.0);
  });

  it('undefined score defaults to 1.0 and is not overwritten by lower-scored hand', () => {
    const canonical = getCase('canonical_right_hand');
    const clenched = getCase('clenched_fist');

    const defaultScoredFirst: HandDetection = {
      handedness: 'Right',
      landmarks: canonical.input[0].landmarks,
    };
    const lowScoredSecond: HandDetection = {
      handedness: 'Right',
      score: 0.2,
      landmarks: clenched.input[0].landmarks,
    };

    const tensor = normalizeFrame([defaultScoredFirst, lowScoredSecond]);
    const canonicalTensor = normalizeFrame([defaultScoredFirst]);
    for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
      expect(tensor[i]).toBe(canonicalTensor[i]);
    }
  });
});
