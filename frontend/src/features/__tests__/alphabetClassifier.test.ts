import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import * as ort from 'onnxruntime-web';
import {
  softmax,
  isZeroPresence,
  rankCandidates,
  handleWorkerMessage,
  setSessionForTesting,
  resetWorkerState,
} from '../../workers/inference.worker';
import {
  DEFAULT_SENSITIVITY_THRESHOLD,
  MIN_SENSITIVITY_THRESHOLD,
  MAX_SENSITIVITY_THRESHOLD,
  THRESHOLD_STEP,
  type WorkerOutMessage,
} from '../../types/inference';

describe('alphabetClassifier decoder and thresholding logic', () => {
  const sampleClasses = [
    'A', 'B', 'C', 'D', 'E',
    'F', 'G', 'H', 'I', 'K',
    'L', 'M', 'N', 'O', 'P',
    'Q', 'R', 'S', 'T', 'U',
    'V', 'W', 'X', 'Y', 'nothing',
  ];

  describe('Numerically Stable Softmax (D-04, Code Example 3)', () => {
    it('calculates valid probability distribution summing to 1.0', () => {
      const logits = new Float32Array([2.0, 1.0, 0.1, -1.0]);
      const probs = softmax(logits);

      expect(probs.length).toBe(4);
      let sum = 0;
      for (let i = 0; i < probs.length; i++) {
        expect(probs[i]).toBeGreaterThanOrEqual(0);
        expect(probs[i]).toBeLessThanOrEqual(1);
        sum += probs[i];
      }
      expect(sum).toBeCloseTo(1.0, 5);
    });

    it('handles large positive logits without overflow to Infinity or NaN (Don’t Hand-Roll Softmax)', () => {
      // Normal Math.exp(1000) overflows to Infinity in IEEE 754
      const extremeLogits = new Float32Array([1000.0, 999.0, 500.0, 0.0]);
      const probs = softmax(extremeLogits);

      expect(Number.isFinite(probs[0])).toBe(true);
      expect(Number.isFinite(probs[1])).toBe(true);
      expect(Number.isNaN(probs[0])).toBe(false);
      expect(probs[0]).toBeGreaterThan(probs[1]);
      // exp(0) / (exp(0) + exp(-1)) = 1 / (1 + 0.367879) ≈ 0.731
      expect(probs[0]).toBeCloseTo(0.731, 2);
      expect(probs[1]).toBeCloseTo(0.269, 2);
    });

    it('preserves strict monotonicity: larger logits yield larger probabilities', () => {
      const logits = new Float32Array([-5.0, 0.0, 3.2, 7.8]);
      const probs = softmax(logits);

      expect(probs[3]).toBeGreaterThan(probs[2]);
      expect(probs[2]).toBeGreaterThan(probs[1]);
      expect(probs[1]).toBeGreaterThan(probs[0]);
    });
  });

  describe('Hardware Zero-Presence Bypass (Decision D-05)', () => {
    it('detects zero-presence when presence flags at indices 63 and 127 are both 0.0', () => {
      const tensor = new Float32Array(128);
      tensor[63] = 0.0;
      tensor[127] = 0.0;

      expect(isZeroPresence(tensor)).toBe(true);
    });

    it('returns false when Slot 0 (Left hand) is present (index 63 is 1.0)', () => {
      const tensor = new Float32Array(128);
      tensor[63] = 1.0;
      tensor[127] = 0.0;

      expect(isZeroPresence(tensor)).toBe(false);
    });

    it('returns false when Slot 1 (Right hand) is present (index 127 is 1.0)', () => {
      const tensor = new Float32Array(128);
      tensor[63] = 0.0;
      tensor[127] = 1.0;

      expect(isZeroPresence(tensor)).toBe(false);
    });

    it('returns false when both hands are present (both 63 and 127 are 1.0)', () => {
      const tensor = new Float32Array(128);
      tensor[63] = 1.0;
      tensor[127] = 1.0;

      expect(isZeroPresence(tensor)).toBe(false);
    });
  });

  describe('Candidate Ranking & Top-3 Runner-ups (Decision D-06)', () => {
    it('ranks candidate classes and extracts top-3 runner-ups excluding top-1', () => {
      const probs = new Float32Array(sampleClasses.length);
      // Let 'A' (index 0) = 0.82, 'S' (index 17) = 0.08, 'E' (index 4) = 0.05, 'M' (index 11) = 0.03
      probs[0] = 0.82;
      probs[17] = 0.08;
      probs[4] = 0.05;
      probs[11] = 0.03;

      const ranking = rankCandidates(probs, sampleClasses, 0.70);

      expect(ranking.top1.label).toBe('A');
      expect(ranking.top1.prob).toBeCloseTo(0.82, 2);
      expect(ranking.confidence).toBe(0.82);
      expect(ranking.isIdle).toBe(false);

      expect(ranking.runnerUps).toHaveLength(3);
      expect(ranking.runnerUps[0]).toEqual({ label: 'S', probability: 0.08 });
      expect(ranking.runnerUps[1]).toEqual({ label: 'E', probability: 0.05 });
      expect(ranking.runnerUps[2]).toEqual({ label: 'M', probability: 0.03 });
    });

    it('rounds runner-up probabilities to 2 decimal places per D-06', () => {
      const probs = new Float32Array(sampleClasses.length);
      probs[0] = 0.70;
      probs[1] = 0.123456;
      probs[2] = 0.087654;
      probs[3] = 0.04321;

      const ranking = rankCandidates(probs, sampleClasses, 0.70);
      expect(ranking.runnerUps[0].probability).toBe(0.12);
      expect(ranking.runnerUps[1].probability).toBe(0.09);
      expect(ranking.runnerUps[2].probability).toBe(0.04);
    });
  });

  describe('Idle & Uncertainty Mapping (Decisions D-04 & ALP-03)', () => {
    it('maps prediction below sensitivity threshold (< 0.70) to isIdle: true', () => {
      const probs = new Float32Array(sampleClasses.length);
      probs[0] = 0.65; // Below 0.70 default threshold

      const ranking = rankCandidates(probs, sampleClasses, 0.70);
      expect(ranking.isIdle).toBe(true);
      expect(ranking.top1.label).toBe('A');
    });

    it('maps "nothing" class prediction to isIdle: true even with high confidence', () => {
      const probs = new Float32Array(sampleClasses.length);
      const nothingIdx = sampleClasses.indexOf('nothing');
      probs[nothingIdx] = 0.95; // High confidence 'nothing'

      const ranking = rankCandidates(probs, sampleClasses, 0.70);
      expect(ranking.top1.label).toBe('nothing');
      expect(ranking.isIdle).toBe(true);
    });

    it('accepts prediction at or above threshold as active (isIdle: false)', () => {
      const probs = new Float32Array(sampleClasses.length);
      probs[0] = 0.70; // Exactly at threshold

      const ranking = rankCandidates(probs, sampleClasses, 0.70);
      expect(ranking.isIdle).toBe(false);
      expect(ranking.confidence).toBe(0.70);
    });

    it('respects sensitivity threshold parameter range (0.50 to 0.90)', () => {
      expect(DEFAULT_SENSITIVITY_THRESHOLD).toBe(0.70);
      expect(MIN_SENSITIVITY_THRESHOLD).toBe(0.50);
      expect(MAX_SENSITIVITY_THRESHOLD).toBe(0.90);
      expect(THRESHOLD_STEP).toBe(0.05);

      const probs = new Float32Array(sampleClasses.length);
      probs[0] = 0.65;

      // At 0.70 -> idle
      expect(rankCandidates(probs, sampleClasses, 0.70).isIdle).toBe(true);
      // Lowered to 0.60 -> active
      expect(rankCandidates(probs, sampleClasses, 0.60).isIdle).toBe(false);
      // Raised to 0.85 -> idle
      expect(rankCandidates(probs, sampleClasses, 0.85).isIdle).toBe(true);
    });
  });

  describe('Worker CLASSIFY Integration with Session', () => {
    let mockPostMessage: ReturnType<typeof vi.fn>;
    let mockSessionRun: ReturnType<typeof vi.fn>;

    beforeEach(() => {
      vi.clearAllMocks();
      resetWorkerState();
      mockPostMessage = vi.fn();

      mockSessionRun = vi.fn().mockImplementation(() => {
        // Return 25 logits where 'A' (index 0) has highest logit
        const logits = new Float32Array(25).fill(0.1);
        logits[0] = 5.0; // High confidence 'A'
        logits[1] = 2.0; // 'B'
        logits[2] = 1.0; // 'C'
        logits[3] = 0.5; // 'D'
        return Promise.resolve({
          output: {
            data: logits,
          },
        });
      });

      setSessionForTesting(
        {
          inputNames: ['input'],
          outputNames: ['output'],
          run: mockSessionRun,
        } as unknown as ort.InferenceSession,
        sampleClasses
      );
    });

    afterEach(() => {
      resetWorkerState();
    });

    it('emits confident RESULT message for active hand gesture', async () => {
      const tensor = new Float32Array(128);
      tensor[127] = 1.0; // Right hand present

      await handleWorkerMessage({ type: 'CLASSIFY', tensor }, mockPostMessage);

      expect(mockSessionRun).toHaveBeenCalledTimes(1);
      expect(mockPostMessage).toHaveBeenCalledWith({
        type: 'RESULT',
        result: expect.objectContaining({
          predictedLabel: 'A',
          isIdle: false,
          confidence: expect.any(Number),
          runnerUps: expect.any(Array),
          latencyMs: expect.any(Number),
        }),
      });

      const result = mockPostMessage.mock.calls[0][0].result;
      expect(result.confidence).toBeGreaterThan(0.70);
      expect(result.runnerUps).toHaveLength(3);
      expect(result.runnerUps[0].label).toBe('B');
    });

    it('skips ONNX execution and emits idle immediately on zero-presence tensor (D-05)', async () => {
      const emptyTensor = new Float32Array(128);
      emptyTensor[63] = 0.0;
      emptyTensor[127] = 0.0;

      await handleWorkerMessage({ type: 'CLASSIFY', tensor: emptyTensor }, mockPostMessage);

      // Verify ONNX session was completely bypassed
      expect(mockSessionRun).not.toHaveBeenCalled();
      expect(mockPostMessage).toHaveBeenCalledWith({
        type: 'RESULT',
        result: {
          predictedLabel: null,
          confidence: 0,
          runnerUps: [],
          isIdle: true,
          latencyMs: 0,
        },
      } satisfies WorkerOutMessage);
    });

    it('emits predictedLabel: null and isIdle: true when top prediction is "nothing"', async () => {
      mockSessionRun.mockImplementation(() => {
        const logits = new Float32Array(25).fill(0.1);
        const nothingIdx = sampleClasses.indexOf('nothing');
        logits[nothingIdx] = 6.0; // High confidence 'nothing'
        return Promise.resolve({
          output: {
            data: logits,
          },
        });
      });

      const tensor = new Float32Array(128);
      tensor[127] = 1.0;

      await handleWorkerMessage({ type: 'CLASSIFY', tensor }, mockPostMessage);

      expect(mockPostMessage).toHaveBeenCalledWith({
        type: 'RESULT',
        result: expect.objectContaining({
          predictedLabel: null,
          isIdle: true,
        }),
      });
    });

    it('emits predictedLabel: null and isIdle: true when confidence is sub-threshold', async () => {
      mockSessionRun.mockImplementation(() => {
        // Flat logits yield equal low confidence across all 25 classes (~0.04 each)
        const logits = new Float32Array(25).fill(1.0);
        return Promise.resolve({
          output: {
            data: logits,
          },
        });
      });

      const tensor = new Float32Array(128);
      tensor[127] = 1.0;

      await handleWorkerMessage({ type: 'CLASSIFY', tensor }, mockPostMessage);

      expect(mockPostMessage).toHaveBeenCalledWith({
        type: 'RESULT',
        result: expect.objectContaining({
          predictedLabel: null,
          isIdle: true,
        }),
      });
    });
  });
});
