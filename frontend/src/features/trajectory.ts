import { FEATURE_VECTOR_SIZE } from '../types/landmarks';

export const TRAJECTORY_WINDOW_SIZE = 24;
export const MOTION_FEATURES_PER_FRAME = 12;
export const TRAJECTORY_FEATURE_DIM = FEATURE_VECTOR_SIZE + MOTION_FEATURES_PER_FRAME;
export const ANCHORS_DIM = 8;

const MIN_PALM_SCALE = Math.fround(1e-4);

const SLOT_LAYOUT = [
  { flagIdx: 63, anchorOff: 0, outOff: 128 },
  { flagIdx: 127, anchorOff: 4, outOff: 134 },
] as const;

function safeFloat32(value: number): number {
  return Number.isFinite(value) ? Math.fround(value) : 0;
}

function defaultNowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

/**
 * Builds a flattened (T, 140) float32 trajectory sequence from T normalized 128-float frames
 * and T 8-float wrist anchors, appending 12 palm-scaled velocity and window-centered features.
 * Substitutes 0 for any non-finite inputs to guarantee safe WASM execution (T-03-01).
 */
export function buildTrajectoryTensor(
  frames128: Float32Array[],
  anchors8: Float32Array[]
): Float32Array {
  if (frames128.length !== anchors8.length) {
    throw new Error(
      `frames128 length (${frames128.length}) must match anchors8 length (${anchors8.length})`
    );
  }

  const numFrames = frames128.length;
  const out = new Float32Array(numFrames * TRAJECTORY_FEATURE_DIM);
  if (numFrames === 0) {
    return out;
  }

  for (let t = 0; t < numFrames; t++) {
    const frame = frames128[t];
    const anchor = anchors8[t];
    if (frame.length !== FEATURE_VECTOR_SIZE) {
      throw new Error(
        `frames128[${t}] must have length ${FEATURE_VECTOR_SIZE}, got ${frame.length}`
      );
    }
    if (anchor.length !== ANCHORS_DIM) {
      throw new Error(
        `anchors8[${t}] must have length ${ANCHORS_DIM}, got ${anchor.length}`
      );
    }

    const rowOffset = t * TRAJECTORY_FEATURE_DIM;
    for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
      out[rowOffset + i] = safeFloat32(frame[i]);
    }
  }

  for (const { flagIdx, anchorOff, outOff } of SLOT_LAYOUT) {
    let activeCount = 0;
    let sumX = Math.fround(0);
    let sumY = Math.fround(0);
    let sumZ = Math.fround(0);
    let sumPalm = Math.fround(0);

    for (let t = 0; t < numFrames; t++) {
      if (out[t * TRAJECTORY_FEATURE_DIM + flagIdx] !== 1.0) {
        continue;
      }
      const anchor = anchors8[t];
      activeCount++;
      sumX = safeFloat32(sumX + safeFloat32(anchor[anchorOff]));
      sumY = safeFloat32(sumY + safeFloat32(anchor[anchorOff + 1]));
      sumZ = safeFloat32(sumZ + safeFloat32(anchor[anchorOff + 2]));
      sumPalm = safeFloat32(sumPalm + safeFloat32(anchor[anchorOff + 3]));
    }

    if (activeCount === 0) {
      continue;
    }

    const countF32 = Math.fround(activeCount);
    const meanX = safeFloat32(sumX / countF32);
    const meanY = safeFloat32(sumY / countF32);
    const meanZ = safeFloat32(sumZ / countF32);
    const meanPalmRaw = safeFloat32(sumPalm / countF32);
    const meanPalm = meanPalmRaw > MIN_PALM_SCALE ? meanPalmRaw : MIN_PALM_SCALE;

    for (let t = 0; t < numFrames; t++) {
      const rowOffset = t * TRAJECTORY_FEATURE_DIM;
      if (out[rowOffset + flagIdx] !== 1.0) {
        continue;
      }

      const anchor = anchors8[t];
      const px = safeFloat32(anchor[anchorOff]);
      const py = safeFloat32(anchor[anchorOff + 1]);
      const pz = safeFloat32(anchor[anchorOff + 2]);
      const palmT = safeFloat32(anchor[anchorOff + 3]);
      const scaleT = palmT > MIN_PALM_SCALE ? palmT : MIN_PALM_SCALE;

      const outBase = rowOffset + outOff;
      out[outBase + 3] = safeFloat32(Math.fround(px - meanX) / meanPalm);
      out[outBase + 4] = safeFloat32(Math.fround(py - meanY) / meanPalm);
      out[outBase + 5] = safeFloat32(Math.fround(pz - meanZ) / meanPalm);

      if (t > 0 && out[(t - 1) * TRAJECTORY_FEATURE_DIM + flagIdx] === 1.0) {
        const prevAnchor = anchors8[t - 1];
        out[outBase] = safeFloat32(
          Math.fround(px - safeFloat32(prevAnchor[anchorOff])) / scaleT
        );
        out[outBase + 1] = safeFloat32(
          Math.fround(py - safeFloat32(prevAnchor[anchorOff + 1])) / scaleT
        );
        out[outBase + 2] = safeFloat32(
          Math.fround(pz - safeFloat32(prevAnchor[anchorOff + 2])) / scaleT
        );
      }
    }
  }

  return out;
}

/**
 * Fixed-capacity ring buffer collecting (frame128, anchor8) pairs for rolling temporal inference.
 * Automatically resets stale history when inter-frame gaps exceed staleGapMs (400ms default)
 * and left-pads shorter prefixes with the earliest active frame up to capacity (24 frames).
 */
export class TrajectoryRingBuffer {
  public readonly capacity: number;
  public readonly staleGapMs: number;
  private readonly frameSlots: Float32Array[];
  private readonly anchorSlots: Float32Array[];
  private writeIndex = 0;
  private activeCount = 0;
  private lastTimestampMs: number | null = null;

  constructor(
    capacity: number = TRAJECTORY_WINDOW_SIZE,
    staleGapMs: number = 400
  ) {
    if (!Number.isInteger(capacity) || capacity <= 0) {
      throw new RangeError(`capacity must be a positive integer, got ${capacity}`);
    }
    if (!Number.isFinite(staleGapMs) || staleGapMs < 0) {
      throw new RangeError(`staleGapMs must be a non-negative finite number, got ${staleGapMs}`);
    }
    this.capacity = capacity;
    this.staleGapMs = staleGapMs;
    this.frameSlots = Array.from({ length: capacity }, () => new Float32Array(FEATURE_VECTOR_SIZE));
    this.anchorSlots = Array.from({ length: capacity }, () => new Float32Array(ANCHORS_DIM));
  }

  public push(
    frame128: Float32Array,
    anchor8: Float32Array,
    nowMs: number = defaultNowMs()
  ): void {
    if (frame128.length !== FEATURE_VECTOR_SIZE) {
      throw new Error(
        `frame128 must have length ${FEATURE_VECTOR_SIZE}, got ${frame128.length}`
      );
    }
    if (anchor8.length !== ANCHORS_DIM) {
      throw new Error(`anchor8 must have length ${ANCHORS_DIM}, got ${anchor8.length}`);
    }

    if (
      this.lastTimestampMs !== null &&
      Number.isFinite(nowMs) &&
      nowMs - this.lastTimestampMs > this.staleGapMs
    ) {
      this.flush();
    }

    const frameTarget = this.frameSlots[this.writeIndex];
    for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
      frameTarget[i] = safeFloat32(frame128[i]);
    }

    const anchorTarget = this.anchorSlots[this.writeIndex];
    for (let i = 0; i < ANCHORS_DIM; i++) {
      anchorTarget[i] = safeFloat32(anchor8[i]);
    }

    this.writeIndex = (this.writeIndex + 1) % this.capacity;
    if (this.activeCount < this.capacity) {
      this.activeCount += 1;
    }
    this.lastTimestampMs = Number.isFinite(nowMs) ? nowMs : this.lastTimestampMs;
  }

  public flush(): void {
    this.writeIndex = 0;
    this.activeCount = 0;
    this.lastTimestampMs = null;
    for (let i = 0; i < this.capacity; i++) {
      this.frameSlots[i].fill(0);
      this.anchorSlots[i].fill(0);
    }
  }

  public getActiveCount(): number {
    return this.activeCount;
  }

  public toSequenceTensor(): Float32Array {
    if (this.activeCount === 0) {
      return new Float32Array(this.capacity * TRAJECTORY_FEATURE_DIM);
    }

    const startIndex = this.activeCount < this.capacity ? 0 : this.writeIndex;
    const padCount = this.capacity - this.activeCount;
    const earliestFrame = this.frameSlots[startIndex];
    const earliestAnchor = this.anchorSlots[startIndex];

    const windowFrames: Float32Array[] = new Array(this.capacity);
    const windowAnchors: Float32Array[] = new Array(this.capacity);

    for (let i = 0; i < padCount; i++) {
      windowFrames[i] = earliestFrame;
      windowAnchors[i] = earliestAnchor;
    }

    for (let i = 0; i < this.activeCount; i++) {
      const slotIdx = (startIndex + i) % this.capacity;
      windowFrames[padCount + i] = this.frameSlots[slotIdx];
      windowAnchors[padCount + i] = this.anchorSlots[slotIdx];
    }

    return buildTrajectoryTensor(windowFrames, windowAnchors);
  }
}
