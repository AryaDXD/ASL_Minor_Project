import { FEATURE_VECTOR_SIZE } from '../types/landmarks';
import { WLASL_SEQUENCE_LENGTH } from '../types/inference';
import { ANCHORS_DIM, buildTrajectoryTensor } from './trajectory';

export interface ResampledClip {
  frames128: Float32Array[];
  anchors8: Float32Array[];
}

function assertFiniteArray(arr: Float32Array, label: string): void {
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) {
      throw new Error(`${label}[${i}] must be finite, got ${arr[i]}`);
    }
  }
}

/**
 * Uniformly resamples a variable-length sequence of (128-float frame, 8-float anchor) pairs
 * to a fixed targetLength (default T=32) using nearest-neighbor index mapping:
 * idx(k) = Math.round((k * (N - 1)) / (T - 1)), matching Python clip_resampler.py.
 */
export function resampleClip(
  frames128: Float32Array[],
  anchors8: Float32Array[],
  targetLength: number = WLASL_SEQUENCE_LENGTH
): ResampledClip {
  if (!Number.isInteger(targetLength) || targetLength <= 0) {
    throw new RangeError(`targetLength must be a positive integer, got ${targetLength}`);
  }
  if (frames128.length === 0) {
    throw new Error('Cannot resample an empty clip (0 frames)');
  }
  if (frames128.length !== anchors8.length) {
    throw new Error(
      `frames128 length (${frames128.length}) must match anchors8 length (${anchors8.length})`
    );
  }

  const numFrames = frames128.length;
  for (let i = 0; i < numFrames; i++) {
    const frame = frames128[i];
    const anchor = anchors8[i];
    if (frame.length !== FEATURE_VECTOR_SIZE) {
      throw new Error(
        `frames128[${i}] must have length ${FEATURE_VECTOR_SIZE}, got ${frame.length}`
      );
    }
    if (anchor.length !== ANCHORS_DIM) {
      throw new Error(
        `anchors8[${i}] must have length ${ANCHORS_DIM}, got ${anchor.length}`
      );
    }
    assertFiniteArray(frame, `frames128[${i}]`);
    assertFiniteArray(anchor, `anchors8[${i}]`);
  }

  const outFrames: Float32Array[] = new Array(targetLength);
  const outAnchors: Float32Array[] = new Array(targetLength);

  for (let k = 0; k < targetLength; k++) {
    const srcIdx =
      numFrames === 1 || targetLength === 1
        ? 0
        : Math.round((k * (numFrames - 1)) / (targetLength - 1));
    outFrames[k] = new Float32Array(frames128[srcIdx]);
    outAnchors[k] = new Float32Array(anchors8[srcIdx]);
  }

  return {
    frames128: outFrames,
    anchors8: outAnchors,
  };
}

/**
 * Resamples a variable-length clip to T=32 and builds the flattened (32, 140) -> 4480-float
 * trajectory tensor for WlaslBiGRU ONNX inference.
 */
export function prepareClipTrajectory(
  frames128: Float32Array[],
  anchors8: Float32Array[]
): Float32Array {
  const { frames128: resampledFrames, anchors8: resampledAnchors } = resampleClip(
    frames128,
    anchors8,
    WLASL_SEQUENCE_LENGTH
  );
  return buildTrajectoryTensor(resampledFrames, resampledAnchors);
}
