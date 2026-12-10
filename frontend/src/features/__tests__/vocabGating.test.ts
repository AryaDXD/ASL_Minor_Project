import { describe, expect, it } from 'vitest';
import {
  DEFAULT_VOCAB_CONFIDENCE_THRESHOLD,
  DEFAULT_VOCAB_ENTROPY_THRESHOLD,
} from '../../types/inference';
import {
  VOCAB_REJECTION_MESSAGES,
  computeNormalizedEntropy,
  evaluateVocabPrediction,
} from '../vocabGating';

const SAMPLE_CLASSES = Array.from({ length: 100 }, (_, i) => `SIGN_${i}`);

function makeOneHotProbs(index: number, length: number = 100): Float32Array {
  const probs = new Float32Array(length);
  probs[index] = 1.0;
  return probs;
}

function makePeakedProbs(
  topIdx: number,
  topProb: number,
  secondIdx: number,
  secondProb: number,
  length: number = 100
): Float32Array {
  const probs = new Float32Array(length);
  probs[topIdx] = topProb;
  probs[secondIdx] = secondProb;
  const remaining = Math.max(0, 1.0 - topProb - secondProb);
  const restCount = length - 2;
  const restVal = restCount > 0 ? remaining / restCount : 0;
  for (let i = 0; i < length; i++) {
    if (i !== topIdx && i !== secondIdx) {
      probs[i] = restVal;
    }
  }
  return probs;
}

describe('vocabGating: normalized Shannon entropy & dual-gate Unknown/Other rejection', () => {
  it('computeNormalizedEntropy returns 0 for one-hot and ~1.0 for uniform 100-class distribution', () => {
    const oneHot = makeOneHotProbs(7, 100);
    expect(computeNormalizedEntropy(oneHot)).toBe(0);

    const uniform = new Float32Array(100).fill(0.01);
    const uniformEntropy = computeNormalizedEntropy(uniform);
    expect(Math.abs(uniformEntropy - 1.0)).toBeLessThan(1e-6);

    // Clamps p <= 1e-12 safely without NaN
    const nearZero = new Float32Array([1.0, 1e-15, 0, -1e-20]);
    expect(Number.isFinite(computeNormalizedEntropy(nearZero))).toBe(true);
    expect(computeNormalizedEntropy(nearZero)).toBe(0);
  });

  it('rejects all 4 OOD gates with exact UI-SPEC humanReason copy', () => {
    const peaked = makePeakedProbs(0, 0.85, 1, 0.1, 100);

    // 1. clip_too_short (< 6 frames)
    const shortRes = evaluateVocabPrediction({
      probs: peaked,
      classes: SAMPLE_CLASSES,
      recordedFrames: 5,
      validHandFrames: 5,
      latencyMs: 3.2,
    });
    expect(shortRes.isUnknown).toBe(true);
    expect(shortRes.predictedGloss).toBeNull();
    expect(shortRes.rejectionReason).toBe('clip_too_short');
    expect(shortRes.humanReason).toBe(VOCAB_REJECTION_MESSAGES.clip_too_short);
    expect(shortRes.humanReason).toBe(
      'Clip too short — hold longer while signing (minimum 0.2s).'
    );

    // 2. insufficient_hands (< 6 valid hand frames)
    const handsRes = evaluateVocabPrediction({
      probs: peaked,
      classes: SAMPLE_CLASSES,
      recordedFrames: 20,
      validHandFrames: 4,
      latencyMs: 3.5,
    });
    expect(handsRes.isUnknown).toBe(true);
    expect(handsRes.predictedGloss).toBeNull();
    expect(handsRes.rejectionReason).toBe('insufficient_hands');
    expect(handsRes.humanReason).toBe(VOCAB_REJECTION_MESSAGES.insufficient_hands);
    expect(handsRes.humanReason).toBe(
      'No clear hand detected during recording — keep hand within frame.'
    );

    // 3. low_confidence (MSP < confidenceThreshold)
    const lowConfProbs = makePeakedProbs(3, 0.42, 4, 0.08, 100);
    const lowConfRes = evaluateVocabPrediction({
      probs: lowConfProbs,
      classes: SAMPLE_CLASSES,
      recordedFrames: 24,
      validHandFrames: 24,
      confidenceThreshold: DEFAULT_VOCAB_CONFIDENCE_THRESHOLD,
      entropyThreshold: DEFAULT_VOCAB_ENTROPY_THRESHOLD,
      latencyMs: 4.1,
    });
    expect(lowConfRes.isUnknown).toBe(true);
    expect(lowConfRes.predictedGloss).toBeNull();
    expect(lowConfRes.rejectionReason).toBe('low_confidence');
    expect(lowConfRes.humanReason).toBe(VOCAB_REJECTION_MESSAGES.low_confidence);
    expect(lowConfRes.humanReason).toBe(
      'Confidence below threshold — sign clearly or lower Vocab Sensitivity.'
    );

    // 4. high_ambiguity (normalizedEntropy > entropyThreshold even if MSP >= threshold)
    // Top-1 = 0.56, remaining 0.44 spread uniformly across 99 classes => high entropy (> 0.55)
    const ambiguousProbs = makePeakedProbs(5, 0.56, 6, 0.44 / 99, 100);
    const highAmbRes = evaluateVocabPrediction({
      probs: ambiguousProbs,
      classes: SAMPLE_CLASSES,
      recordedFrames: 24,
      validHandFrames: 24,
      confidenceThreshold: 0.55,
      entropyThreshold: 0.55,
      latencyMs: 4.4,
    });
    expect(highAmbRes.isUnknown).toBe(true);
    expect(highAmbRes.predictedGloss).toBeNull();
    expect(highAmbRes.rejectionReason).toBe('high_ambiguity');
    expect(highAmbRes.humanReason).toBe(VOCAB_REJECTION_MESSAGES.high_ambiguity);
    expect(highAmbRes.humanReason).toBe(
      'High ambiguity across multiple signs — perform a distinct WLASL100 sign.'
    );
  });

  it('accepts confident low-entropy predictions with Top-3 runnerUps sorted and rounded', () => {
    const probs = new Float32Array(100);
    probs[12] = 0.824;
    probs[4] = 0.116;
    probs[9] = 0.044;
    probs[1] = 0.016;

    const res = evaluateVocabPrediction({
      probs,
      classes: SAMPLE_CLASSES,
      recordedFrames: 30,
      validHandFrames: 28,
      confidenceThreshold: DEFAULT_VOCAB_CONFIDENCE_THRESHOLD,
      entropyThreshold: DEFAULT_VOCAB_ENTROPY_THRESHOLD,
      latencyMs: 5.7,
    });

    expect(res.isUnknown).toBe(false);
    expect(res.predictedGloss).toBe('SIGN_12');
    expect(res.confidence).toBe(0.82);
    expect(res.rejectionReason).toBeNull();
    expect(res.humanReason).toBeNull();
    expect(res.normalizedEntropy).toBeLessThanOrEqual(DEFAULT_VOCAB_ENTROPY_THRESHOLD);
    expect(res.latencyMs).toBe(5.7);
    expect(res.runnerUps).toEqual([
      { label: 'SIGN_12', probability: 0.82 },
      { label: 'SIGN_4', probability: 0.12 },
      { label: 'SIGN_9', probability: 0.04 },
    ]);
  });
});
