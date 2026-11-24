import { describe, it, expect, vi } from 'vitest';
import type { HandLandmarkerResult, NormalizedLandmark } from '@mediapipe/tasks-vision';
import { toHandDetections } from '../hooks/useHandLandmarker';
import { normalizeFrame, computePalmDistance } from '../features/normalization';
import { FEATURE_VECTOR_SIZE } from '../types/landmarks';

describe('perception to normalization pipeline integration (LND-01, LND-03, DEP-03)', () => {
  // Helper creating 21 valid landmark coordinates for a simulated hand
  const createMockHand = (wristX: number, wristY: number, middleMcpX: number, middleMcpY: number): NormalizedLandmark[] => {
    const landmarks: NormalizedLandmark[] = [];
    // P0: Wrist
    landmarks.push({ x: wristX, y: wristY, z: 0.0, visibility: 1.0 });

    // P1..P4: Thumb
    for (let i = 1; i <= 4; i++) {
      landmarks.push({ x: wristX - 0.03 * i, y: wristY - 0.02 * i, z: -0.01 * i, visibility: 1.0 });
    }
    // P5..P8: Index
    for (let i = 1; i <= 4; i++) {
      landmarks.push({ x: wristX - 0.01 * i, y: wristY - 0.04 * i, z: -0.01 * i, visibility: 1.0 });
    }
    // P9: Middle MCP
    landmarks.push({ x: middleMcpX, y: middleMcpY, z: -0.01, visibility: 1.0 });
    // P10..P12: Middle PIP, DIP, Tip
    for (let i = 1; i <= 3; i++) {
      landmarks.push({ x: middleMcpX, y: middleMcpY - 0.03 * i, z: -0.01 * (i + 1), visibility: 1.0 });
    }
    // P13..P16: Ring
    for (let i = 1; i <= 4; i++) {
      landmarks.push({ x: wristX + 0.02 * i, y: wristY - 0.04 * i, z: -0.01 * i, visibility: 1.0 });
    }
    // P17..P20: Pinky
    for (let i = 1; i <= 4; i++) {
      landmarks.push({ x: wristX + 0.04 * i, y: wristY - 0.03 * i, z: -0.01 * i, visibility: 1.0 });
    }

    return landmarks;
  };

  it('transforms single Right hand detection into 128-float tensor with Slot 1 active', () => {
    const rightHandLandmarks = createMockHand(0.5, 0.7, 0.52, 0.55);
    const mockResult: HandLandmarkerResult = {
      landmarks: [rightHandLandmarks],
      worldLandmarks: [rightHandLandmarks],
      handedness: [[{ index: 0, score: 0.97, categoryName: 'Right', displayName: 'Right' }]],
      handednesses: [[{ index: 0, score: 0.97, categoryName: 'Right', displayName: 'Right' }]],
    };

    const handDetections = toHandDetections(mockResult);
    expect(handDetections).toHaveLength(1);
    expect(handDetections[0].handedness).toBe('Right');

    const tensor = normalizeFrame(handDetections);

    // Contract: 128 floats Float32Array
    expect(tensor).toBeInstanceOf(Float32Array);
    expect(tensor.length).toBe(FEATURE_VECTOR_SIZE);

    // Slot 0 (Left Hand): presence flag at index 63 must be 0.0
    expect(tensor[63]).toBe(0.0);
    // All coordinates in Slot 0 must be 0.0
    for (let i = 0; i < 63; i++) {
      expect(tensor[i]).toBe(0.0);
    }

    // Slot 1 (Right Hand): presence flag at index 127 must be 1.0
    expect(tensor[127]).toBe(1.0);

    // Right hand wrist (P0) at indices 64, 65, 66 must be translated to origin (0, 0, 0)
    expect(tensor[64]).toBe(0.0); // x0
    expect(tensor[65]).toBe(0.0); // y0
    expect(tensor[66]).toBe(0.0); // z0

    // Rigid palm distance d_palm = ||P9 - P0||
    const p0 = rightHandLandmarks[0];
    const p9 = rightHandLandmarks[9];
    const dPalm = computePalmDistance(p0, p9);
    expect(dPalm).toBeGreaterThan(0.1);

    // Normalized P9 (Middle MCP) at indices 64 + 9*3 = 91, 92, 93
    const p9NormX = tensor[64 + 9 * 3];
    const p9NormY = tensor[64 + 9 * 3 + 1];
    const p9NormZ = tensor[64 + 9 * 3 + 2];
    const normalizedPalmDist = Math.sqrt(p9NormX * p9NormX + p9NormY * p9NormY + p9NormZ * p9NormZ);
    // After dividing by d_palm, the distance from wrist (0) to middle MCP (9) is strictly 1.0
    expect(normalizedPalmDist).toBeCloseTo(1.0, 4);
  });

  it('transforms two hands (Left and Right) into slots 0 and 1 simultaneously', () => {
    const rightHandLandmarks = createMockHand(0.6, 0.7, 0.62, 0.55);
    const leftHandLandmarks = createMockHand(0.4, 0.7, 0.38, 0.55);

    const mockResult: HandLandmarkerResult = {
      landmarks: [rightHandLandmarks, leftHandLandmarks],
      worldLandmarks: [rightHandLandmarks, leftHandLandmarks],
      handedness: [
        [{ index: 0, score: 0.95, categoryName: 'Right', displayName: 'Right' }],
        [{ index: 1, score: 0.91, categoryName: 'Left', displayName: 'Left' }],
      ],
      handednesses: [
        [{ index: 0, score: 0.95, categoryName: 'Right', displayName: 'Right' }],
        [{ index: 1, score: 0.91, categoryName: 'Left', displayName: 'Left' }],
      ],
    };

    const handDetections = toHandDetections(mockResult);
    expect(handDetections).toHaveLength(2);

    const tensor = normalizeFrame(handDetections);

    // Both presence flags must be 1.0
    expect(tensor[63]).toBe(1.0);  // Left hand presence
    expect(tensor[127]).toBe(1.0); // Right hand presence

    // Both wrists translated to origin
    expect(tensor[0]).toBe(0.0);  // Left wrist x
    expect(tensor[1]).toBe(0.0);  // Left wrist y
    expect(tensor[2]).toBe(0.0);  // Left wrist z

    expect(tensor[64]).toBe(0.0); // Right wrist x
    expect(tensor[65]).toBe(0.0); // Right wrist y
    expect(tensor[66]).toBe(0.0); // Right wrist z
  });

  it('handles zero hands gracefully producing zero-filled 128-float tensor', () => {
    const mockResult: HandLandmarkerResult = {
      landmarks: [],
      worldLandmarks: [],
      handedness: [],
      handednesses: [],
    };

    const handDetections = toHandDetections(mockResult);
    const tensor = normalizeFrame(handDetections);

    expect(tensor.length).toBe(128);
    expect(tensor[63]).toBe(0.0);
    expect(tensor[127]).toBe(0.0);

    for (let i = 0; i < 128; i++) {
      expect(tensor[i]).toBe(0.0);
    }
  });

  it('detects when hands drift near frame boundaries (x, y not in [0.05, 0.95])', () => {
    const isNearEdge = (landmarks: NormalizedLandmark[][]): boolean => {
      for (const hand of landmarks) {
        for (const pt of hand) {
          if (pt.x < 0.05 || pt.x > 0.95 || pt.y < 0.05 || pt.y > 0.95) {
            return true;
          }
        }
      }
      return false;
    };

    const centeredHand = createMockHand(0.5, 0.5, 0.5, 0.4);
    expect(isNearEdge([centeredHand])).toBe(false);

    // Hand drifting out on left boundary (x = 0.02)
    const edgeHandLeft = createMockHand(0.02, 0.5, 0.04, 0.4);
    expect(isNearEdge([edgeHandLeft])).toBe(true);

    // Hand drifting out on top boundary (y = 0.03)
    const edgeHandTop = createMockHand(0.5, 0.03, 0.5, 0.01);
    expect(isNearEdge([edgeHandTop])).toBe(true);
  });

  it('enforces zero video frame network transmission (DEP-03, T-01-08)', () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    const rightHandLandmarks = createMockHand(0.5, 0.7, 0.52, 0.55);
    const mockResult: HandLandmarkerResult = {
      landmarks: [rightHandLandmarks],
      worldLandmarks: [rightHandLandmarks],
      handedness: [[{ index: 0, score: 0.98, categoryName: 'Right', displayName: 'Right' }]],
      handednesses: [[{ index: 0, score: 0.98, categoryName: 'Right', displayName: 'Right' }]],
    };

    // Run perception to normalization pipeline
    const detections = toHandDetections(mockResult);
    const tensor = normalizeFrame(detections);

    // Assert tensor produced strictly locally without network dispatch
    expect(tensor).toBeDefined();
    expect(fetchSpy).not.toHaveBeenCalled();

    fetchSpy.mockRestore();
  });
});
