export interface LandmarkPoint {
  x: number;
  y: number;
  z: number;
}

export type Handedness = 'Left' | 'Right';

export interface HandDetection {
  landmarks: LandmarkPoint[];
  handedness: Handedness;
  score?: number;
}

export const POINTS_PER_HAND = 21;
export const FLOATS_PER_COORDINATE = 3;
export const FLOATS_PER_HAND = 64;
export const FEATURE_VECTOR_SIZE = 128;
