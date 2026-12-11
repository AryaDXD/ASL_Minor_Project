export interface RunnerUpCandidate {
  label: string;
  probability: number;
}

export type PredictionSource = 'static' | 'dynamic';

export type RecognitionMode = 'fingerspelling' | 'vocabulary';

export type VocabRejectionReason =
  | 'clip_too_short'
  | 'insufficient_hands'
  | 'low_confidence'
  | 'high_ambiguity';

export interface VocabClassificationResult {
  predictedGloss: string | null;
  confidence: number;
  normalizedEntropy: number;
  runnerUps: RunnerUpCandidate[];
  isUnknown: boolean;
  rejectionReason: VocabRejectionReason | null;
  humanReason: string | null;
  latencyMs: number;
}

export interface ClassificationResult {
  predictedLabel: string | null;
  confidence: number;
  runnerUps: RunnerUpCandidate[];
  isIdle: boolean;
  latencyMs: number;
  source?: PredictionSource;
}

export type WorkerInMessage =
  | {
      type: 'INIT';
      modelUrl: string;
      classesUrl?: string;
      threshold?: number;
      dynamicModelUrl?: string;
      dynamicClassesUrl?: string;
    }
  | {
      type: 'SET_THRESHOLD';
      threshold: number;
    }
  | {
      type: 'CLASSIFY';
      tensor: Float32Array;
      handAnchors?: Float32Array;
    }
  | {
      type: 'RESET_TRAJECTORY';
    }
  | {
      type: 'INIT_VOCAB';
      vocabModelUrl: string;
      vocabClassesUrl?: string;
    }
  | {
      type: 'CLASSIFY_CLIP';
      trajectory: Float32Array;
      recordedFrames: number;
      validHandFrames: number;
      confidenceThreshold?: number;
      entropyThreshold?: number;
    };

export type WorkerOutMessage =
  | {
      type: 'READY';
    }
  | {
      type: 'RESULT';
      result: ClassificationResult;
    }
  | {
      type: 'VOCAB_READY';
    }
  | {
      type: 'VOCAB_RESULT';
      result: VocabClassificationResult;
    }
  | {
      type: 'ERROR';
      error: string;
      scope?: 'static' | 'vocab';
    };

export const DEFAULT_SENSITIVITY_THRESHOLD = 0.70;
export const MIN_SENSITIVITY_THRESHOLD = 0.50;
export const MAX_SENSITIVITY_THRESHOLD = 0.90;
export const THRESHOLD_STEP = 0.05;

export const MIN_CLIP_FRAMES = 6;
export const MAX_CLIP_FRAMES = 120;
export const WLASL_SEQUENCE_LENGTH = 32;
export const DEFAULT_VOCAB_CONFIDENCE_THRESHOLD = 0.55;
export const MIN_VOCAB_CONFIDENCE_THRESHOLD = 0.35;
export const MAX_VOCAB_CONFIDENCE_THRESHOLD = 0.85;
export const DEFAULT_VOCAB_ENTROPY_THRESHOLD = 0.55;

export type SpeedPresetId = 'fast' | 'balanced' | 'deliberate';

export interface SpeedPresetConfig {
  id: SpeedPresetId;
  label: string;
  dwellMs: number;
  majorityRatio: number;
  minFrames: number;
  cooldownMs: number;
}

export const SPEED_PRESETS: Record<SpeedPresetId, SpeedPresetConfig> = {
  fast: {
    id: 'fast',
    label: 'Fast',
    dwellMs: 240,
    majorityRatio: 0.65,
    minFrames: 4,
    cooldownMs: 280,
  },
  balanced: {
    id: 'balanced',
    label: 'Balanced',
    dwellMs: 375,
    majorityRatio: 0.70,
    minFrames: 5,
    cooldownMs: 400,
  },
  deliberate: {
    id: 'deliberate',
    label: 'Deliberate',
    dwellMs: 625,
    majorityRatio: 0.80,
    minFrames: 7,
    cooldownMs: 550,
  },
};

export const LATERAL_BOUNCE_THRESHOLD = 0.35;
export const DYNAMIC_SUPPRESSION_MS = 500;
export const RELEASE_GAP_MS = 120;

export interface DecoderSnapshot {
  candidateLabel: string | null;
  ghostLabel: string | null;
  dwellProgress: number;
  committedChar: string | null;
  isRepeatGuarded: boolean;
  isInCooldown: boolean;
  activeSource: PredictionSource | null;
  suppressedLabels: string[];
}
