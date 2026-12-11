import * as ort from 'onnxruntime-web';
import type {
  WorkerInMessage,
  WorkerOutMessage,
  RunnerUpCandidate,
} from '../types/inference';
import {
  DEFAULT_SENSITIVITY_THRESHOLD,
  DEFAULT_VOCAB_CONFIDENCE_THRESHOLD,
  DEFAULT_VOCAB_ENTROPY_THRESHOLD,
  WLASL_SEQUENCE_LENGTH,
} from '../types/inference';
import { evaluateVocabPrediction } from '../features/vocabGating';
import {
  TrajectoryRingBuffer,
  TRAJECTORY_WINDOW_SIZE,
  TRAJECTORY_FEATURE_DIM,
  ANCHORS_DIM,
} from '../features/trajectory';

// Configure ONNX Runtime Web WASM paths (Pitfall 1 mitigation)
ort.env.wasm.wasmPaths = '/wasm/';
ort.env.wasm.numThreads = 1; // Single-thread WASM SIMD avoids SharedArrayBuffer COOP/COEP headers (DEP-01)

let session: ort.InferenceSession | null = null;
let classes: string[] = [];
let dynamicSession: ort.InferenceSession | null = null;
let dynamicClasses: string[] = [];
let vocabSession: ort.InferenceSession | null = null;
let vocabClasses: string[] = [];
let currentThreshold: number = DEFAULT_SENSITIVITY_THRESHOLD;
const trajectoryBuffer = new TrajectoryRingBuffer(TRAJECTORY_WINDOW_SIZE, 400);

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
  if (!Number.isFinite(top1.prob)) {
    return {
      top1: { label: 'nothing', prob: 0 },
      runnerUps: [],
      isIdle: true,
      confidence: 0,
    };
  }
  const confidence = Math.round(top1.prob * 100) / 100;
  // Decision D-04 and ALP-03:
  // Predictions below threshold or predicting the 'nothing' class are mapped to Idle
  // Compare against Math.fround(threshold) so Float32Array boundary values like 0.70 pass while 0.696 fails
  const isIdle = top1.label === 'nothing' || top1.prob < Math.fround(threshold);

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
    hasDynamicSession: dynamicSession !== null,
    dynamicClasses: [...dynamicClasses],
    hasVocabSession: vocabSession !== null,
    vocabClasses: [...vocabClasses],
    trajectoryActiveCount: trajectoryBuffer.getActiveCount(),
    currentThreshold,
  };
}

export function resetWorkerState() {
  session = null;
  classes = [];
  dynamicSession = null;
  dynamicClasses = [];
  vocabSession = null;
  vocabClasses = [];
  trajectoryBuffer.flush();
  currentThreshold = DEFAULT_SENSITIVITY_THRESHOLD;
}

export function setSessionForTesting(
  mockSession: ort.InferenceSession | null,
  mockClasses: string[] = [],
  mockDynamicSession: ort.InferenceSession | null = null,
  mockDynamicClasses: string[] = [],
  mockVocabSession: ort.InferenceSession | null = null,
  mockVocabClasses: string[] = []
) {
  session = mockSession;
  classes = mockClasses;
  dynamicSession = mockDynamicSession;
  dynamicClasses = mockDynamicClasses;
  vocabSession = mockVocabSession;
  vocabClasses = mockVocabClasses;
}

function validateHandAnchors(handAnchors: Float32Array): string | null {
  if (!(handAnchors instanceof Float32Array) || handAnchors.length !== ANCHORS_DIM) {
    return `Invalid handAnchors input: expected Float32Array of length ${ANCHORS_DIM}, got ${
      handAnchors instanceof Float32Array ? `length ${handAnchors.length}` : typeof handAnchors
    }`;
  }
  for (let i = 0; i < ANCHORS_DIM; i++) {
    if (!Number.isFinite(handAnchors[i])) {
      return `Invalid handAnchors input: non-finite value at index ${i}`;
    }
  }
  return null;
}

export async function handleWorkerMessage(
  data: WorkerInMessage,
  postMsg: (msg: WorkerOutMessage) => void
): Promise<void> {
  if (!data || typeof data !== 'object' || typeof (data as { type?: unknown }).type !== 'string') {
    postMsg({
      type: 'ERROR',
      error: 'Invalid worker message payload',
    });
    return;
  }

  if (data.type === 'INIT') {
    try {
      currentThreshold = data.threshold ?? DEFAULT_SENSITIVITY_THRESHOLD;
      trajectoryBuffer.flush();

      const classesUrl = data.classesUrl ?? '/models/alphabet_classes.json';
      const res = await fetch(classesUrl);
      if (!res.ok) {
        throw new Error(`Failed to load classes from ${classesUrl}: HTTP ${res.status}`);
      }
      const nextClasses: string[] = await res.json();

      const nextSession = await ort.InferenceSession.create(data.modelUrl, {
        executionProviders: ['wasm'],
      });

      let nextDynamicSession: ort.InferenceSession | null = null;
      let nextDynamicClasses: string[] = [];

      if (data.dynamicModelUrl) {
        const dynamicClassesUrl =
          data.dynamicClassesUrl ?? '/models/dynamic_jz_classes.json';
        const dynRes = await fetch(dynamicClassesUrl);
        if (!dynRes.ok) {
          throw new Error(
            `Failed to load dynamic classes from ${dynamicClassesUrl}: HTTP ${dynRes.status}`
          );
        }
        nextDynamicClasses = await dynRes.json();

        nextDynamicSession = await ort.InferenceSession.create(data.dynamicModelUrl, {
          executionProviders: ['wasm'],
        });
      }

      classes = nextClasses;
      session = nextSession;
      dynamicClasses = nextDynamicClasses;
      dynamicSession = nextDynamicSession;

      postMsg({ type: 'READY' });
    } catch (err) {
      postMsg({
        type: 'ERROR',
        scope: 'static',
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (data.type === 'SET_THRESHOLD') {
    currentThreshold = data.threshold;
    return;
  }

  if (data.type === 'RESET_TRAJECTORY') {
    trajectoryBuffer.flush();
    return;
  }

  if (data.type === 'INIT_VOCAB') {
    try {
      const vocabClassesUrl = data.vocabClassesUrl ?? '/models/wlasl100_classes.json';
      const res = await fetch(vocabClassesUrl);
      if (!res.ok) {
        throw new Error(
          `Failed to load vocab classes from ${vocabClassesUrl}: HTTP ${res.status}`
        );
      }
      const nextVocabClasses: string[] = await res.json();

      const nextVocabSession = await ort.InferenceSession.create(data.vocabModelUrl, {
        executionProviders: ['wasm'],
      });

      vocabClasses = nextVocabClasses;
      vocabSession = nextVocabSession;

      postMsg({ type: 'VOCAB_READY' });
    } catch (err) {
      postMsg({
        type: 'ERROR',
        scope: 'vocab',
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (data.type === 'CLASSIFY_CLIP') {
    if (!vocabSession || vocabClasses.length === 0) {
      postMsg({
        type: 'ERROR',
        scope: 'vocab',
        error: 'Vocabulary session not initialized',
      });
      return;
    }

    const expectedLen = WLASL_SEQUENCE_LENGTH * TRAJECTORY_FEATURE_DIM;
    const trajectory = data.trajectory;
    if (!(trajectory instanceof Float32Array) || trajectory.length !== expectedLen) {
      postMsg({
        type: 'ERROR',
        scope: 'vocab',
        error: `Invalid trajectory input: expected Float32Array of length ${expectedLen}, got ${
          trajectory instanceof Float32Array ? `length ${trajectory.length}` : typeof trajectory
        }`,
      });
      return;
    }

    for (let i = 0; i < trajectory.length; i++) {
      if (!Number.isFinite(trajectory[i])) {
        postMsg({
          type: 'ERROR',
          scope: 'vocab',
          error: `Invalid trajectory input: non-finite value at index ${i}`,
        });
        return;
      }
    }

    const start = performance.now();
    try {
      const seqTensor = new ort.Tensor('float32', trajectory, [
        1,
        WLASL_SEQUENCE_LENGTH,
        TRAJECTORY_FEATURE_DIM,
      ]);
      const inputName = vocabSession.inputNames[0] || 'input';
      const outputName = vocabSession.outputNames[0] || 'output';

      const outputMap = await vocabSession.run({ [inputName]: seqTensor });
      const rawLogits = outputMap[outputName].data as Float32Array;
      const probs = softmax(rawLogits);
      const latencyMs = Math.round((performance.now() - start) * 10) / 10;

      const result = evaluateVocabPrediction({
        probs,
        classes: vocabClasses,
        recordedFrames: data.recordedFrames,
        validHandFrames: data.validHandFrames,
        confidenceThreshold:
          data.confidenceThreshold ?? DEFAULT_VOCAB_CONFIDENCE_THRESHOLD,
        entropyThreshold: data.entropyThreshold ?? DEFAULT_VOCAB_ENTROPY_THRESHOLD,
        latencyMs,
      });

      postMsg({
        type: 'VOCAB_RESULT',
        result,
      });
    } catch (err) {
      postMsg({
        type: 'ERROR',
        scope: 'vocab',
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (data.type === 'CLASSIFY') {
    if (!session || classes.length === 0) {
      postMsg({
        type: 'ERROR',
        scope: 'static',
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
        scope: 'static',
        error: `Invalid tensor input: expected Float32Array of length 128, got ${
          tensor instanceof Float32Array ? `length ${tensor.length}` : typeof tensor
        }`,
      });
      return;
    }

    // Threat model T-03-15 mitigation (WR-03):
    // Reject non-finite values in 128-float tensor prior to isZeroPresence/session.run
    for (let i = 0; i < tensor.length; i++) {
      if (!Number.isFinite(tensor[i])) {
        postMsg({
          type: 'ERROR',
          scope: 'static',
          error: `Invalid tensor input: non-finite value at index ${i}`,
        });
        return;
      }
    }

    // Threat model T-03-09 mitigation:
    // Validate optional 8-float finite handAnchors prior to TrajectoryRingBuffer push
    if (data.handAnchors !== undefined) {
      const anchorError = validateHandAnchors(data.handAnchors);
      if (anchorError !== null) {
        postMsg({
          type: 'ERROR',
          scope: 'static',
          error: anchorError,
        });
        return;
      }
    }

    const start = performance.now();

    // Decision D-05: Hardware zero-presence bypass in worker
    if (isZeroPresence(tensor)) {
      trajectoryBuffer.flush();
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

      if (data.handAnchors !== undefined) {
        trajectoryBuffer.push(tensor, data.handAnchors, performance.now());
      }

      if (
        dynamicSession !== null &&
        dynamicClasses.length === 3 &&
        trajectoryBuffer.getActiveCount() >= 10
      ) {
        const seqTensor = new ort.Tensor(
          'float32',
          trajectoryBuffer.toSequenceTensor(),
          [1, TRAJECTORY_WINDOW_SIZE, TRAJECTORY_FEATURE_DIM]
        );
        const dynInputName = dynamicSession.inputNames[0] || 'input';
        const dynOutputName = dynamicSession.outputNames[0] || 'output';

        const dynOutputMap = await dynamicSession.run({ [dynInputName]: seqTensor });
        const dynRawLogits = dynOutputMap[dynOutputName].data as Float32Array;
        const dynProbs = softmax(dynRawLogits);

        const dynRanked = Array.from(dynProbs)
          .map((prob, idx) => ({
            label: dynamicClasses[idx] ?? `class_${idx}`,
            prob,
          }))
          .sort((a, b) => b.prob - a.prob);

        const dynTop1 = dynRanked[0];
        const dynConf = dynTop1 ? Math.round(dynTop1.prob * 100) / 100 : 0;
        const dynamicGate = Math.max(currentThreshold, 0.80);

        if (
          dynTop1 &&
          (dynTop1.label === 'J' || dynTop1.label === 'Z') &&
          dynConf >= dynamicGate
        ) {
          // Decision D-04: Flush trajectory immediately so completed stroke cannot re-trigger
          trajectoryBuffer.flush();

          const combinedMap = new Map<string, number>();
          if (top1.label !== 'nothing' && top1.label !== dynTop1.label) {
            combinedMap.set(top1.label, confidence);
          }
          for (const candidate of runnerUps) {
            if (
              candidate.label !== 'nothing' &&
              candidate.label !== dynTop1.label &&
              !combinedMap.has(candidate.label)
            ) {
              combinedMap.set(candidate.label, candidate.probability);
            }
          }
          for (const dynCand of dynRanked.slice(1)) {
            if (
              dynCand.label !== 'Non-Dynamic' &&
              dynCand.label !== dynTop1.label &&
              !combinedMap.has(dynCand.label)
            ) {
              combinedMap.set(dynCand.label, Math.round(dynCand.prob * 100) / 100);
            }
          }

          const combinedRunnerUps: RunnerUpCandidate[] = Array.from(combinedMap.entries())
            .map(([label, probability]) => ({ label, probability }))
            .sort((a, b) => b.probability - a.probability)
            .slice(0, 3);

          const latencyMs = Math.round((performance.now() - start) * 10) / 10;

          postMsg({
            type: 'RESULT',
            result: {
              predictedLabel: dynTop1.label,
              confidence: dynConf,
              runnerUps: combinedRunnerUps,
              isIdle: false,
              latencyMs,
              source: 'dynamic',
            },
          });
          return;
        }
      }

      const latencyMs = Math.round((performance.now() - start) * 10) / 10;

      postMsg({
        type: 'RESULT',
        result: {
          predictedLabel: isIdle ? null : top1.label,
          confidence,
          runnerUps,
          isIdle,
          latencyMs,
          source: 'static',
        },
      });
    } catch (err) {
      postMsg({
        type: 'ERROR',
        scope: 'static',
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
    try {
      await handleWorkerMessage(e.data, (msg) => workerScope.postMessage(msg));
    } catch (err) {
      workerScope.postMessage({
        type: 'ERROR',
        error: err instanceof Error ? err.message : String(err),
      });
    }
  };
}
