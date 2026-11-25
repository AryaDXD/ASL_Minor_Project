export interface RunnerUpCandidate {
  label: string;
  probability: number;
}

export interface ClassificationResult {
  predictedLabel: string | null;
  confidence: number;
  runnerUps: RunnerUpCandidate[];
  isIdle: boolean;
  latencyMs: number;
}

export type WorkerInMessage =
  | {
      type: 'INIT';
      modelUrl: string;
      classesUrl?: string;
      threshold?: number;
    }
  | {
      type: 'SET_THRESHOLD';
      threshold: number;
    }
  | {
      type: 'CLASSIFY';
      tensor: Float32Array;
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
      type: 'ERROR';
      error: string;
    };

export const DEFAULT_SENSITIVITY_THRESHOLD = 0.70;
export const MIN_SENSITIVITY_THRESHOLD = 0.50;
export const MAX_SENSITIVITY_THRESHOLD = 0.90;
export const THRESHOLD_STEP = 0.05;
