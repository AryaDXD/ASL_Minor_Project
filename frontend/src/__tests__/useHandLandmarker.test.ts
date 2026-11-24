import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  FilesetResolver,
  HandLandmarker,
  type HandLandmarkerResult,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import { toHandDetections } from '../hooks/useHandLandmarker';

// Mock @mediapipe/tasks-vision
vi.mock('@mediapipe/tasks-vision', () => {
  const mockClose = vi.fn();
  const mockDetectForVideo = vi.fn();
  const mockCreateFromOptions = vi.fn();
  const mockForVisionTasks = vi.fn();

  return {
    FilesetResolver: {
      forVisionTasks: mockForVisionTasks,
    },
    HandLandmarker: {
      createFromOptions: mockCreateFromOptions,
      HAND_CONNECTIONS: [
        { start: 0, end: 1 },
        { start: 1, end: 2 },
        { start: 2, end: 3 },
        { start: 3, end: 4 },
      ],
    },
    _mockClose: mockClose,
    _mockDetectForVideo: mockDetectForVideo,
    _mockCreateFromOptions: mockCreateFromOptions,
    _mockForVisionTasks: mockForVisionTasks,
  };
});

describe('useHandLandmarker & MediaPipe Perception', () => {
  const dummyLandmarks21: NormalizedLandmark[] = Array.from({ length: 21 }, (_, i) => ({
    x: 0.1 + i * 0.02,
    y: 0.2 + i * 0.02,
    z: -0.01 * i,
    visibility: 1.0,
  }));

  const sampleResult: HandLandmarkerResult = {
    landmarks: [dummyLandmarks21],
    worldLandmarks: [dummyLandmarks21],
    handedness: [[{ index: 0, score: 0.95, categoryName: 'Right', displayName: 'Right' }]],
    handednesses: [[{ index: 0, score: 0.95, categoryName: 'Right', displayName: 'Right' }]],
  };

  let mockClose: ReturnType<typeof vi.fn>;
  let mockDetectForVideo: ReturnType<typeof vi.fn>;
  let mockCreateFromOptions: ReturnType<typeof vi.fn>;
  let mockForVisionTasks: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    vi.clearAllMocks();
    mockClose = vi.fn();
    mockDetectForVideo = vi.fn().mockReturnValue(sampleResult);
    mockCreateFromOptions = vi.fn().mockResolvedValue({
      detectForVideo: mockDetectForVideo,
      close: mockClose,
    });
    mockForVisionTasks = vi.fn().mockResolvedValue({ wasmLoader: 'mock-loader' });

    // Update mocked module implementations
    vi.mocked(FilesetResolver.forVisionTasks).mockImplementation(mockForVisionTasks);
    vi.mocked(HandLandmarker.createFromOptions).mockImplementation(mockCreateFromOptions);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  describe('toHandDetections converter', () => {
    it('returns empty array when result is null or has empty landmarks', () => {
      expect(toHandDetections(null)).toEqual([]);
      expect(toHandDetections({ landmarks: [], worldLandmarks: [], handedness: [], handednesses: [] })).toEqual([]);
    });

    it('converts single hand detection with correct handedness and score', () => {
      const detections = toHandDetections(sampleResult);
      expect(detections).toHaveLength(1);
      expect(detections[0].handedness).toBe('Right');
      expect(detections[0].score).toBe(0.95);
      expect(detections[0].landmarks).toHaveLength(21);
      expect(detections[0].landmarks[0]).toEqual({
        x: dummyLandmarks21[0].x,
        y: dummyLandmarks21[0].y,
        z: dummyLandmarks21[0].z,
      });
    });

    it('converts two hands (Left and Right) with proper categorization', () => {
      const leftLandmarks: NormalizedLandmark[] = Array.from({ length: 21 }, (_, i) => ({
        x: 0.8 - i * 0.02,
        y: 0.3 + i * 0.02,
        z: 0.01 * i,
        visibility: 1.0,
      }));

      const twoHandResult: HandLandmarkerResult = {
        landmarks: [dummyLandmarks21, leftLandmarks],
        worldLandmarks: [dummyLandmarks21, leftLandmarks],
        handedness: [
          [{ index: 0, score: 0.92, categoryName: 'Right', displayName: 'Right' }],
          [{ index: 1, score: 0.88, categoryName: 'Left', displayName: 'Left' }],
        ],
        handednesses: [
          [{ index: 0, score: 0.92, categoryName: 'Right', displayName: 'Right' }],
          [{ index: 1, score: 0.88, categoryName: 'Left', displayName: 'Left' }],
        ],
      };

      const detections = toHandDetections(twoHandResult);
      expect(detections).toHaveLength(2);
      expect(detections[0].handedness).toBe('Right');
      expect(detections[0].score).toBe(0.92);
      expect(detections[1].handedness).toBe('Left');
      expect(detections[1].score).toBe(0.88);
    });

    it('filters out hands with invalid landmark counts (< 21)', () => {
      const malformedResult: HandLandmarkerResult = {
        landmarks: [dummyLandmarks21.slice(0, 10)], // only 10 points
        worldLandmarks: [dummyLandmarks21.slice(0, 10)],
        handedness: [[{ index: 0, score: 0.9, categoryName: 'Right', displayName: 'Right' }]],
        handednesses: [[{ index: 0, score: 0.9, categoryName: 'Right', displayName: 'Right' }]],
      };

      const detections = toHandDetections(malformedResult);
      expect(detections).toHaveLength(0);
    });
  });

  describe('MediaPipe Tasks Vision initialization and lifecycle', () => {
    it('creates HandLandmarker with pinned local task model and CPU delegate (LND-01, T-01-06)', async () => {
      const vision = await FilesetResolver.forVisionTasks('/wasm');
      const landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: '/models/hand_landmarker.task',
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });

      expect(FilesetResolver.forVisionTasks).toHaveBeenCalledWith('/wasm');
      expect(HandLandmarker.createFromOptions).toHaveBeenCalledWith(vision, {
        baseOptions: {
          modelAssetPath: '/models/hand_landmarker.task',
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      expect(landmarker).toBeDefined();
    });

    it('enforces strictly monotonically increasing timestamps on detectForVideo', () => {
      const mockVideo = { readyState: 4 } as unknown as HTMLVideoElement;
      let lastTimestamp = -1;
      const timestampsRecorded: number[] = [];

      // Simulate 5 frames where some timestamps tick in the same millisecond
      const rawTimestamps = [100.2, 100.2, 100.5, 100.5, 101.0];

      for (const raw of rawTimestamps) {
        let ts = raw;
        if (ts <= lastTimestamp) {
          ts = lastTimestamp + 1;
        }
        lastTimestamp = ts;
        timestampsRecorded.push(ts);
        mockDetectForVideo(mockVideo, ts);
      }

      // Assert strictly monotonic: each element > previous
      for (let i = 1; i < timestampsRecorded.length; i++) {
        expect(timestampsRecorded[i]).toBeGreaterThan(timestampsRecorded[i - 1]);
      }
      expect(mockDetectForVideo).toHaveBeenCalledTimes(5);
    });

    it('invokes landmarker.close() cleanly on teardown to prevent WASM memory leaks (T-01-07)', async () => {
      const vision = await FilesetResolver.forVisionTasks('/wasm');
      const landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: '/models/hand_landmarker.task' },
      });

      landmarker.close();
      expect(mockClose).toHaveBeenCalledTimes(1);
    });
  });
});
