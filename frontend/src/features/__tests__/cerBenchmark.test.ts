import { describe, expect, it } from 'vitest';
import {
  FIFTY_WORD_SUITE,
  computeCer,
  computeLevenshteinDistance,
  runSequenceDecoderCerBenchmark,
} from '../cerBenchmark';
import type { ClassificationResult } from '../../types/inference';

describe('cerBenchmark', () => {
  it('defines a standardized 50-word uppercase suite covering A-Z, double letters, and J/Z', () => {
    expect(FIFTY_WORD_SUITE).toHaveLength(50);

    const unique = new Set(FIFTY_WORD_SUITE);
    expect(unique.size).toBe(50);

    for (const word of FIFTY_WORD_SUITE) {
      expect(word).toMatch(/^[A-Z]+$/);
    }

    // Required double-letter words
    for (const w of ['HELLO', 'JAZZ', 'PIZZA', 'LETTER', 'BOOK']) {
      expect(FIFTY_WORD_SUITE).toContain(w);
    }

    // Required dynamic J/Z words
    for (const w of ['JUMP', 'ZEBRA', 'QUIZ', 'JAZZ']) {
      expect(FIFTY_WORD_SUITE).toContain(w);
    }

    // Full A-Z letter coverage across the 50-word suite
    const coveredLetters = new Set(FIFTY_WORD_SUITE.join('').split(''));
    expect(coveredLetters.size).toBe(26);
  });

  it('computes exact Levenshtein edit distance and CER', () => {
    expect(computeLevenshteinDistance(['H', 'E', 'L', 'L', 'O'], ['H', 'E', 'L', 'L', 'O'])).toBe(0);
    expect(computeLevenshteinDistance(['H', 'E', 'L', 'L', 'O'], ['H', 'E', 'L', 'O'])).toBe(1);
    expect(computeLevenshteinDistance(['J', 'A', 'Z', 'Z'], ['J', 'A', 'Z', 'I'])).toBe(1);
    expect(computeLevenshteinDistance([], ['A', 'B'])).toBe(2);

    const summary = computeCer([
      { reference: 'HELLO', hypothesis: 'HELLO' }, // 0/5
      { reference: 'JAZZ', hypothesis: 'JAZ' },    // 1/4
    ]);
    expect(summary.totalEdits).toBe(1);
    expect(summary.totalRefChars).toBe(9);
    expect(summary.cer).toBeCloseTo(1 / 9, 6);
    expect(summary.exactWordMatchRate).toBeCloseTo(0.5, 6);
  });

  it('replays all 50 words through SequenceDecoder("balanced") with 0.0 CER on clean samples', () => {
    const result = runSequenceDecoderCerBenchmark();
    expect(result.totalWords).toBe(50);
    expect(result.perWord).toHaveLength(50);
    expect(result.cer).toBe(0);
    expect(result.exactWordMatchRate).toBe(1);
    expect(result.totalEdits).toBe(0);
  });

  it('handles noisy per-class test-split probability samples deterministically', () => {
    const samples: Record<string, ClassificationResult[]> = {};
    for (const ch of 'ABCDEFGHIJKLMNOPQRSTUVWXYZ') {
      const isDyn = ch === 'J' || ch === 'Z';
      samples[ch] = [
        {
          predictedLabel: ch,
          confidence: 0.92,
          runnerUps: [{ label: ch, probability: 0.92 }],
          isIdle: false,
          latencyMs: 1.5,
          source: isDyn ? 'dynamic' : 'static',
        },
        {
          predictedLabel: ch,
          confidence: 0.85,
          runnerUps: [{ label: ch, probability: 0.85 }],
          isIdle: false,
          latencyMs: 1.6,
          source: isDyn ? 'dynamic' : 'static',
        },
      ];
    }

    const run1 = runSequenceDecoderCerBenchmark(samples, 123);
    const run2 = runSequenceDecoderCerBenchmark(samples, 123);
    expect(run1).toEqual(run2);
    expect(run1.cer).toBeLessThan(0.05);
  });
});
