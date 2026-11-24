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

describe('normalization parity suite', () => {
  it('canonical right hand parity against Python reference', () => {
    const caseData = golden.cases.find((c) => c.name === 'canonical_right_hand');
    expect(caseData).toBeDefined();
    if (!caseData) return;

    const tensor = normalizeFrame(caseData.input);

    // Shape and type contracts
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

    // Numerical parity against golden expected output <= 1e-5 tolerance
    let maxDiff = 0.0;
    for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
      const diff = Math.abs(tensor[i] - caseData.expected_output[i]);
      if (diff > maxDiff) {
        maxDiff = diff;
      }
      expect(diff).toBeLessThanOrEqual(golden.tolerance);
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
      }

      // Parity check
      for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
        const diff = Math.abs(tensor[i] - caseData.expected_output[i]);
        expect(diff).toBeLessThanOrEqual(golden.tolerance);
      }
    }
  });
});
