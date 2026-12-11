import {
  type HandDetection,
  type LandmarkPoint,
  FEATURE_VECTOR_SIZE,
  FLOATS_PER_COORDINATE,
  FLOATS_PER_HAND,
  POINTS_PER_HAND,
} from '../types/landmarks';

export const HAND_ANCHORS_SIZE = 8;

export function computePalmDistance(p0: LandmarkPoint, p9: LandmarkPoint): number {
  const dx9 = p9.x - p0.x;
  const dy9 = p9.y - p0.y;
  const dz9 = p9.z - p0.z;
  return Math.sqrt(dx9 * dx9 + dy9 * dy9 + dz9 * dz9);
}

function selectBestHands(hands: HandDetection[]): {
  bestLeft: HandDetection | null;
  bestRight: HandDetection | null;
} {
  // Group hands by slot: Slot 0 = Left, Slot 1 = Right
  let bestLeft: HandDetection | null = null;
  let bestRight: HandDetection | null = null;

  for (const hand of hands) {
    if (!hand.landmarks || hand.landmarks.length !== POINTS_PER_HAND) continue;
    const score = hand.score ?? 1.0;
    if (hand.handedness === 'Left') {
      if (!bestLeft || score > (bestLeft.score ?? 1.0)) {
        bestLeft = hand;
      }
    } else if (hand.handedness === 'Right') {
      if (!bestRight || score > (bestRight.score ?? 1.0)) {
        bestRight = hand;
      }
    }
  }

  return { bestLeft, bestRight };
}

function writeHandSlot(target: Float32Array, offset: number, points: LandmarkPoint[]): void {
  const p0 = points[0];
  const p9 = points[9];

  // Rigid anatomical palm distance (D-04)
  const dPalm = computePalmDistance(p0, p9);
  const scale = Number.isFinite(dPalm) && dPalm > 1e-6 ? 1.0 / dPalm : 1.0;

  for (let i = 0; i < POINTS_PER_HAND; i++) {
    const pt = points[i];
    const base = offset + i * FLOATS_PER_COORDINATE;
    const vx = (pt.x - p0.x) * scale;
    const vy = (pt.y - p0.y) * scale;
    const vz = (pt.z - p0.z) * scale;
    target[base] = Number.isFinite(vx) ? Math.fround(vx) : 0;
    target[base + 1] = Number.isFinite(vy) ? Math.fround(vy) : 0;
    target[base + 2] = Number.isFinite(vz) ? Math.fround(vz) : 0;
  }

  // Presence flag at index 63 of hand slot (D-02, D-03)
  target[offset + 63] = 1.0;
}

function writeHandAnchorSlot(target: Float32Array, offset: number, points: LandmarkPoint[]): void {
  const p0 = points[0];
  const p9 = points[9];
  const dPalm = computePalmDistance(p0, p9);

  target[offset] = Number.isFinite(p0.x) ? Math.fround(p0.x) : 0;
  target[offset + 1] = Number.isFinite(p0.y) ? Math.fround(p0.y) : 0;
  target[offset + 2] = Number.isFinite(p0.z) ? Math.fround(p0.z) : 0;
  target[offset + 3] = Number.isFinite(dPalm) ? Math.fround(dPalm) : 0;
}

export function normalizeFrame(hands: HandDetection[]): Float32Array {
  const tensor = new Float32Array(FEATURE_VECTOR_SIZE);
  const { bestLeft, bestRight } = selectBestHands(hands);

  if (bestLeft) {
    writeHandSlot(tensor, 0, bestLeft.landmarks);
  }
  if (bestRight) {
    writeHandSlot(tensor, FLOATS_PER_HAND, bestRight.landmarks);
  }

  return tensor;
}

/**
 * Extracts 8-float global wrist anchors [L_x0, L_y0, L_z0, L_dPalm, R_x0, R_y0, R_z0, R_dPalm]
 * using the exact Slot 0 (Left) / Slot 1 (Right) selection as normalizeFrame.
 */
export function extractHandAnchors(hands: HandDetection[]): Float32Array {
  const anchors = new Float32Array(HAND_ANCHORS_SIZE);
  const { bestLeft, bestRight } = selectBestHands(hands);

  if (bestLeft) {
    writeHandAnchorSlot(anchors, 0, bestLeft.landmarks);
  }
  if (bestRight) {
    writeHandAnchorSlot(anchors, 4, bestRight.landmarks);
  }

  return anchors;
}
