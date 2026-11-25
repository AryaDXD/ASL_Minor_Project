import * as ort from 'onnxruntime-web';
import type {
  WorkerInMessage,
  WorkerOutMessage,
  RunnerUpCandidate,
} from '../types/inference';
import { DEFAULT_SENSITIVITY_THRESHOLD } from '../types/inference';

// Configure ONNX Runtime Web WASM paths (Pitfall 1 mitigation)
ort.env.wasm.wasmPaths = '/wasm/';
ort.env.wasm.numThreads = 1; // Single-thread WASM SIMD avoids SharedArrayBuffer COOP/COEP headers (DEP-01)

let session: ort.InferenceSession | null = null;
let classes: string[] = [];
let currentThreshold: number = DEFAULT_SENSITIVITY_THRESHOLD;

/**
 * Numerically stable max-subtracted softmax calculation.
 * Prevents IEEE 754 overflow to Infinity with large logits.
 */
export function softmax(logits: Float32Array): Float32Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > max) max = logits[i];
  }

  let sum = 0;
  const exps = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    exps[i] = Math.exp(logits[i] - max);
    sum += exps[i];
  }

  const probs = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    probs[i] = exps[i] / (sum || 1.0);
  }
  return probs;
}

/**
 * Hardware zero-presence check (Decision D-05).
 * Tensor index 63 represents Slot 0 (Left hand) presence flag.
 * Tensor index 127 represents Slot 1 (Right hand) presence flag.
 */
export function isZeroPresence(tensor: Float32Array): boolean {
  return tensor[63] === 0.0 && tensor[127] === 0.0;
}

export interface RankedPrediction {
  top1: { label: string; prob: number };
  runnerUps: RunnerUpCandidate[];
  isIdle: boolean;
  confidence: number;
}

export function rankCandidates(
  probs: Float32Array,
  classList: string[],
  threshold: number
): RankedPrediction {
  const indexed = Array.from(probs).map((prob, idx) => ({
    label: classList[idx] ?? `class_${idx}`,
    prob,
  }));
  indexed.sort((a, b) => b.prob - a.prob);

  const top1 = indexed[0] ?? { label: 'nothing', prob: 0 };
  const confidence = Math.round(top1.prob * 100) / 100;
  // Decision D-04 and ALP-03:
  // Predictions below threshold or predicting the 'nothing' class are mapped to Idle
  const isIdle = top1.label === 'nothing' || confidence < threshold;

  // CR-02 Fix: When sub-threshold, top1 is not accepted as predictedLabel.
  // Including top1 in runnerUps (indices 0..2) guarantees the user can still see the most probable
  // candidate in runner-ups disambiguation rather than discarding it.
  const runnerUps: RunnerUpCandidate[] = (isIdle && top1.label !== 'nothing'
    ? indexed.slice(0, 3)
    : indexed.slice(1, 4)
  ).map((c) => ({
    label: c.label,
    probability: Math.round(c.prob * 100) / 100,
  }));

  return {
    top1,
    runnerUps,
    isIdle,
    confidence,
  };
}

export function getWorkerState() {
  return {
    hasSession: session !== null,
    classes: [...classes],
    currentThreshold,
  };
}

export function resetWorkerState() {
  session = null;
  classes = [];
  currentThreshold = DEFAULT_SENSITIVITY_THRESHOLD;
}

export function setSessionForTesting(
  mockSession: ort.InferenceSession | null,
  mockClasses: string[] = []
) {
  session = mockSession;
  classes = mockClasses;
}

export async function handleWorkerMessage(
  data: WorkerInMessage,
  postMsg: (msg: WorkerOutMessage) => void
): Promise<void> {
  if (data.type === 'INIT') {
    try {
      currentThreshold = data.threshold ?? DEFAULT_SENSITIVITY_THRESHOLD;
      const classesUrl = data.classesUrl ?? '/models/alphabet_classes.json';
      const res = await fetch(classesUrl);
      if (!res.ok) {
        throw new Error(`Failed to load classes from ${classesUrl}: HTTP ${res.status}`);
      }
      classes = await res.json();

      session = await ort.InferenceSession.create(data.modelUrl, {
        executionProviders: ['wasm'],
      });

      postMsg({ type: 'READY' });
    } catch (err) {
      postMsg({
        type: 'ERROR',
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (data.type === 'SET_THRESHOLD') {
    currentThreshold = data.threshold;
    return;
  }

  if (data.type === 'CLASSIFY') {
    if (!session || classes.length === 0) {
      postMsg({
        type: 'ERROR',
        error: 'Inference session not initialized',
      });
      return;
    }

    const tensor = data.tensor;

    // Threat model T-02-04 mitigation:
    // Validate tensor type (Float32Array) and length (128)
    if (!(tensor instanceof Float32Array) || tensor.length !== 128) {
      postMsg({
        type: 'ERROR',
        error: `Invalid tensor input: expected Float32Array of length 128, got ${
          tensor instanceof Float32Array ? `length ${tensor.length}` : typeof tensor
        }`,
      });
      return;
    }

    const start = performance.now();

    // Decision D-05: Hardware zero-presence bypass in worker
    if (isZeroPresence(tensor)) {
      postMsg({
        type: 'RESULT',
        result: {
          predictedLabel: null,
          confidence: 0,
          runnerUps: [],
          isIdle: true,
          latencyMs: 0,
        },
      });
      return;
    }

    try {
      const inputTensor = new ort.Tensor('float32', tensor, [1, 128]);
      const inputName = session.inputNames[0] || 'input';
      const outputName = session.outputNames[0] || 'output';

      const outputMap = await session.run({ [inputName]: inputTensor });
      const rawLogits = outputMap[outputName].data as Float32Array;
      const probs = softmax(rawLogits);

      const { top1, runnerUps, isIdle, confidence } = rankCandidates(
        probs,
        classes,
        currentThreshold
      );

      const latencyMs = Math.round((performance.now() - start) * 10) / 10;

      postMsg({
        type: 'RESULT',
        result: {
          predictedLabel: isIdle ? null : top1.label,
          confidence,
          runnerUps,
          isIdle,
          latencyMs,
        },
      });
    } catch (err) {
      postMsg({
        type: 'ERROR',
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }
}

// Attach to worker scope if running in a Worker or Window environment
if (typeof self !== 'undefined') {
  const workerScope = self as unknown as {
    postMessage: (msg: WorkerOutMessage) => void;
    onmessage: ((e: MessageEvent<WorkerInMessage>) => void | Promise<void>) | null;
  };

  workerScope.onmessage = async (e: MessageEvent<WorkerInMessage>) => {
    await handleWorkerMessage(e.data, (msg) => workerScope.postMessage(msg));
  };
}
