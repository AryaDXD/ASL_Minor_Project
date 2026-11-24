import {
  type HandDetection,
  type LandmarkPoint,
  FEATURE_VECTOR_SIZE,
  FLOATS_PER_COORDINATE,
  FLOATS_PER_HAND,
  POINTS_PER_HAND,
} from '../types/landmarks';

export function computePalmDistance(p0: LandmarkPoint, p9: LandmarkPoint): number {
  const dx9 = p9.x - p0.x;
  const dy9 = p9.y - p0.y;
  const dz9 = p9.z - p0.z;
  return Math.sqrt(dx9 * dx9 + dy9 * dy9 + dz9 * dz9);
}

function writeHandSlot(target: Float32Array, offset: number, points: LandmarkPoint[]): void {
  const p0 = points[0];
  const p9 = points[9];

  // Rigid anatomical palm distance (D-04)
  const dPalm = computePalmDistance(p0, p9);
  const scale = dPalm > 1e-6 ? 1.0 / dPalm : 1.0;

  for (let i = 0; i < POINTS_PER_HAND; i++) {
    const pt = points[i];
    const base = offset + i * FLOATS_PER_COORDINATE;
    target[base] = Math.fround((pt.x - p0.x) * scale);
    target[base + 1] = Math.fround((pt.y - p0.y) * scale);
    target[base + 2] = Math.fround((pt.z - p0.z) * scale);
  }

  // Presence flag at index 63 of hand slot (D-02, D-03)
  target[offset + 63] = 1.0;
}

export function normalizeFrame(hands: HandDetection[]): Float32Array {
  const tensor = new Float32Array(FEATURE_VECTOR_SIZE);

  // Group hands by slot: Slot 0 = Left, Slot 1 = Right
  let bestLeft: HandDetection | null = null;
  let bestRight: HandDetection | null = null;

  for (const hand of hands) {
    if (!hand.landmarks || hand.landmarks.length !== POINTS_PER_HAND) continue;
    const score = hand.score ?? 1.0;
    if (hand.handedness === 'Left') {
      if (!bestLeft || score > (bestLeft.score ?? 0)) {
        bestLeft = hand;
      }
    } else if (hand.handedness === 'Right') {
      if (!bestRight || score > (bestRight.score ?? 0)) {
        bestRight = hand;
      }
    }
  }

  if (bestLeft) {
    writeHandSlot(tensor, 0, bestLeft.landmarks);
  }
  if (bestRight) {
    writeHandSlot(tensor, FLOATS_PER_HAND, bestRight.landmarks);
  }

  return tensor;
}
