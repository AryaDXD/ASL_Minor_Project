import {
  DEFAULT_VOCAB_CONFIDENCE_THRESHOLD,
  DEFAULT_VOCAB_ENTROPY_THRESHOLD,
  MIN_CLIP_FRAMES,
  type RunnerUpCandidate,
  type VocabClassificationResult,
  type VocabRejectionReason,
} from '../types/inference';

export const VOCAB_REJECTION_MESSAGES: Record<VocabRejectionReason, string> = {
  clip_too_short: 'Clip too short — hold longer while signing (minimum 0.2s).',
  insufficient_hands:
    'No clear hand detected during recording — keep hand within frame.',
  low_confidence:
    'Confidence below threshold — sign clearly or lower Vocab Sensitivity.',
  high_ambiguity:
    'High ambiguity across multiple signs — perform a distinct WLASL100 sign.',
};

const PROB_EPSILON = 1e-12;

/**
 * Computes normalized Shannon entropy H(p) / log(K) in [0, 1].
 * Clamps probabilities <= 1e-12 to avoid log(0) / NaN (T-04-05).
 */
export function computeNormalizedEntropy(probs: Float32Array): number {
  const numClasses = probs.length;
  if (numClasses <= 1) {
    return 0;
  }

  const maxEntropy = Math.log(numClasses);
  if (maxEntropy <= 0) {
    return 0;
  }

  let entropy = 0;
  for (let i = 0; i < numClasses; i++) {
    const p = probs[i];
    if (Number.isFinite(p) && p > PROB_EPSILON) {
      entropy -= p * Math.log(p);
    }
  }

  const normalized = entropy / maxEntropy;
  if (!Number.isFinite(normalized) || normalized <= 0) {
    return 0;
  }
  return normalized >= 1 ? 1 : normalized;
}

export interface EvaluateVocabPredictionParams {
  probs: Float32Array;
  classes: string[];
  recordedFrames: number;
  validHandFrames: number;
  confidenceThreshold?: number;
  entropyThreshold?: number;
  latencyMs?: number;
}

/**
 * Evaluates a WLASL100 softmax probability vector through the 4-gate Unknown/Other pipeline:
 * 1. clip_too_short (recordedFrames < MIN_CLIP_FRAMES)
 * 2. insufficient_hands (validHandFrames < MIN_CLIP_FRAMES)
 * 3. low_confidence (MSP < confidenceThreshold)
 * 4. high_ambiguity (normalizedEntropy > entropyThreshold)
 */
export function evaluateVocabPrediction({
  probs,
  classes,
  recordedFrames,
  validHandFrames,
  confidenceThreshold = DEFAULT_VOCAB_CONFIDENCE_THRESHOLD,
  entropyThreshold = DEFAULT_VOCAB_ENTROPY_THRESHOLD,
  latencyMs = 0,
}: EvaluateVocabPredictionParams): VocabClassificationResult {
  const indexed = Array.from(probs).map((prob, idx) => ({
    label: classes[idx] ?? `class_${idx}`,
    prob: Number.isFinite(prob) ? prob : 0,
  }));
  indexed.sort((a, b) => b.prob - a.prob);

  const top1 = indexed[0] ?? { label: '', prob: 0 };
  const confidence = Math.round(top1.prob * 100) / 100;
  const normalizedEntropy = computeNormalizedEntropy(probs);
  const runnerUps: RunnerUpCandidate[] = indexed.slice(0, 3).map((c) => ({
    label: c.label,
    probability: Math.round(c.prob * 100) / 100,
  }));

  let rejectionReason: VocabRejectionReason | null = null;
  if (recordedFrames < MIN_CLIP_FRAMES) {
    rejectionReason = 'clip_too_short';
  } else if (validHandFrames < MIN_CLIP_FRAMES) {
    rejectionReason = 'insufficient_hands';
  } else if (top1.prob < confidenceThreshold) {
    rejectionReason = 'low_confidence';
  } else if (normalizedEntropy > entropyThreshold) {
    rejectionReason = 'high_ambiguity';
  }

  if (rejectionReason !== null) {
    return {
      predictedGloss: null,
      confidence,
      normalizedEntropy,
      runnerUps,
      isUnknown: true,
      rejectionReason,
      humanReason: VOCAB_REJECTION_MESSAGES[rejectionReason],
      latencyMs,
    };
  }

  return {
    predictedGloss: top1.label || null,
    confidence,
    normalizedEntropy,
    runnerUps,
    isUnknown: false,
    rejectionReason: null,
    humanReason: null,
    latencyMs,
  };
}
