import { describe, it, expect, vi, beforeEach } from 'vitest';
import {
  AlphabetClassifierController,
  INITIAL_IDLE_RESULT,
} from '../useAlphabetClassifier';
import type {
  WorkerInMessage,
  WorkerOutMessage,
  ClassificationResult,
} from '../../types/inference';

describe('useAlphabetClassifier and AlphabetClassifierController', () => {
  let mockPostMessage: ReturnType<typeof vi.fn>;
  let mockTerminate: ReturnType<typeof vi.fn>;
  let mockWorker: Worker;
  let onStateChange: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    mockPostMessage = vi.fn();
    mockTerminate = vi.fn();

    mockWorker = {
      postMessage: mockPostMessage,
      terminate: mockTerminate,
      onmessage: null,
      onerror: null,
    } as unknown as Worker;

    onStateChange = vi.fn();
  });

  const createTestController = (options = {}) => {
    return new AlphabetClassifierController(
      {
        modelUrl: '/models/alphabet_mlp.onnx',
        classesUrl: '/models/alphabet_classes.json',
        threshold: 0.70,
        ...options,
      },
      () => mockWorker,
      onStateChange
    );
  };

  describe('Web Worker Lifecycle Management (DEP-02)', () => {
    it('instantiates worker and posts INIT message with configured URLs and threshold', () => {
      const controller = createTestController({ threshold: 0.75 });

      expect(mockPostMessage).toHaveBeenCalledWith({
        type: 'INIT',
        modelUrl: '/models/alphabet_mlp.onnx',
        classesUrl: '/models/alphabet_classes.json',
        threshold: 0.75,
      } satisfies WorkerInMessage);

      expect(controller.getIsReady()).toBe(false);
      expect(controller.getResult()).toEqual(INITIAL_IDLE_RESULT);
    });

    it('sets isReady to true when worker emits READY message', () => {
      const controller = createTestController();

      controller.handleWorkerMessage({ type: 'READY' } satisfies WorkerOutMessage);

      expect(controller.getIsReady()).toBe(true);
      expect(onStateChange).toHaveBeenCalledWith(
        expect.objectContaining({ isReady: true, error: null })
      );
    });

    it('calls worker.terminate() and resets state when controller terminates', () => {
      const controller = createTestController();
      controller.handleWorkerMessage({ type: 'READY' });

      controller.terminate();

      expect(mockTerminate).toHaveBeenCalledTimes(1);
      expect(controller.getIsReady()).toBe(false);
      expect(controller.getIsBusy()).toBe(false);
    });

    it('captures worker ERROR message and updates state', () => {
      const controller = createTestController();

      controller.handleWorkerMessage({
        type: 'ERROR',
        error: 'Failed to evaluate ONNX graph',
      } satisfies WorkerOutMessage);

      expect(controller.getError()).toBe('Failed to evaluate ONNX graph');
      expect(onStateChange).toHaveBeenCalledWith(
        expect.objectContaining({ error: 'Failed to evaluate ONNX graph' })
      );
    });

    it('captures worker onerror runtime event and updates state', () => {
      const controller = createTestController();

      controller.handleWorkerError({
        message: 'WASM out of memory',
      } as ErrorEvent);

      expect(controller.getError()).toBe('WASM out of memory');
      expect(onStateChange).toHaveBeenCalledWith(
        expect.objectContaining({ error: 'WASM out of memory' })
      );
    });
  });

  describe('Non-blocking Drop-Frame Backpressure (Decision D-08, Threat T-02-05)', () => {
    it('dispatches frame when worker is idle and marks isBusy to true', () => {
      const controller = createTestController();
      controller.handleWorkerMessage({ type: 'READY' });

      const tensor = new Float32Array(128);
      tensor[127] = 1.0; // Right hand present

      const dispatched = controller.processFrame(tensor);

      expect(dispatched).toBe(true);
      expect(controller.getIsBusy()).toBe(true);
      expect(mockPostMessage).toHaveBeenCalledWith({
        type: 'CLASSIFY',
        tensor,
      } satisfies WorkerInMessage);
    });

    it('drops intermediate frames when worker is busy evaluating', () => {
      const controller = createTestController();
      controller.handleWorkerMessage({ type: 'READY' });

      const frame1 = new Float32Array(128);
      frame1[127] = 1.0;
      const frame2 = new Float32Array(128);
      frame2[127] = 1.0;

      // First frame dispatched
      const dispatched1 = controller.processFrame(frame1);
      expect(dispatched1).toBe(true);
      expect(controller.getIsBusy()).toBe(true);

      // Second frame arrives while worker is still busy
      const dispatched2 = controller.processFrame(frame2);
      expect(dispatched2).toBe(false); // Dropped immediately
      expect(mockPostMessage).toHaveBeenCalledTimes(2); // 1 for INIT, 1 for frame1 (no frame2)
    });

    it('resets isBusy to false when worker responds with RESULT, enabling subsequent frames', () => {
      const controller = createTestController();
      controller.handleWorkerMessage({ type: 'READY' });

      const frame1 = new Float32Array(128);
      frame1[127] = 1.0;
      controller.processFrame(frame1);
      expect(controller.getIsBusy()).toBe(true);

      // Worker responds with RESULT
      const mockResult: ClassificationResult = {
        predictedLabel: 'A',
        confidence: 0.94,
        runnerUps: [{ label: 'S', probability: 0.04 }],
        isIdle: false,
        latencyMs: 1.8,
      };

      controller.handleWorkerMessage({
        type: 'RESULT',
        result: mockResult,
      } satisfies WorkerOutMessage);

      expect(controller.getIsBusy()).toBe(false);
      expect(controller.getResult()).toEqual(mockResult);

      // Next frame should now be accepted
      const frame3 = new Float32Array(128);
      frame3[127] = 1.0;
      const dispatched3 = controller.processFrame(frame3);
      expect(dispatched3).toBe(true);
      expect(controller.getIsBusy()).toBe(true);
    });

    it('resets isBusy to false when worker responds with ERROR', () => {
      const controller = createTestController();
      controller.handleWorkerMessage({ type: 'READY' });

      const tensor = new Float32Array(128);
      tensor[127] = 1.0;
      controller.processFrame(tensor);
      expect(controller.getIsBusy()).toBe(true);

      controller.handleWorkerMessage({
        type: 'ERROR',
        error: 'Execution failed',
      });

      expect(controller.getIsBusy()).toBe(false);
    });
  });

  describe('Main-Thread Hardware Zero-Presence Bypass (Decision D-05)', () => {
    it('bypasses worker dispatch and resets to idle when both presence flags (63 and 127) are 0.0', () => {
      const controller = createTestController();
      controller.handleWorkerMessage({ type: 'READY' });

      // First simulate active state
      controller.handleWorkerMessage({
        type: 'RESULT',
        result: {
          predictedLabel: 'B',
          confidence: 0.88,
          runnerUps: [],
          isIdle: false,
          latencyMs: 2.1,
        },
      });
      expect(controller.getResult().isIdle).toBe(false);

      // Now incoming frame has zero presence (hands lowered)
      const emptyTensor = new Float32Array(128);
      emptyTensor[63] = 0.0;
      emptyTensor[127] = 0.0;

      const dispatched = controller.processFrame(emptyTensor);

      expect(dispatched).toBe(false); // Bypassed
      expect(controller.getIsBusy()).toBe(false);
      expect(controller.getResult().isIdle).toBe(true);
      expect(controller.getResult().predictedLabel).toBeNull();
      expect(mockPostMessage).not.toHaveBeenCalledWith(
        expect.objectContaining({ type: 'CLASSIFY' })
      );
    });

    it('dispatches to worker when Left hand is present (index 63 is 1.0)', () => {
      const controller = createTestController();
      controller.handleWorkerMessage({ type: 'READY' });

      const leftHandTensor = new Float32Array(128);
      leftHandTensor[63] = 1.0;
      leftHandTensor[127] = 0.0;

      const dispatched = controller.processFrame(leftHandTensor);
      expect(dispatched).toBe(true);
    });

    it('dispatches to worker when Right hand is present (index 127 is 1.0)', () => {
      const controller = createTestController();
      controller.handleWorkerMessage({ type: 'READY' });

      const rightHandTensor = new Float32Array(128);
      rightHandTensor[63] = 0.0;
      rightHandTensor[127] = 1.0;

      const dispatched = controller.processFrame(rightHandTensor);
      expect(dispatched).toBe(true);
    });
  });

  describe('Dynamic Sensitivity Threshold Syncing (Decision D-04)', () => {
    it('posts SET_THRESHOLD message when threshold changes after READY', () => {
      const controller = createTestController({ threshold: 0.70 });
      controller.handleWorkerMessage({ type: 'READY' });

      controller.setThreshold(0.85);

      expect(mockPostMessage).toHaveBeenCalledWith({
        type: 'SET_THRESHOLD',
        threshold: 0.85,
      } satisfies WorkerInMessage);
    });

    it('does not send duplicate SET_THRESHOLD message if threshold value has not changed', () => {
      const controller = createTestController({ threshold: 0.70 });
      controller.handleWorkerMessage({ type: 'READY' });

      controller.setThreshold(0.70); // Same value

      expect(mockPostMessage).not.toHaveBeenCalledWith({
        type: 'SET_THRESHOLD',
        threshold: 0.70,
      });
    });
  });

  describe('Input Validation & Safety (Threat T-02-04)', () => {
    it('ignores frames with invalid tensor length (< 128 or > 128)', () => {
      const controller = createTestController();
      controller.handleWorkerMessage({ type: 'READY' });

      const invalidTensor = new Float32Array(64);
      const dispatched = controller.processFrame(invalidTensor);

      expect(dispatched).toBe(false);
      expect(controller.getIsBusy()).toBe(false);
      expect(mockPostMessage).not.toHaveBeenCalledWith(
        expect.objectContaining({ type: 'CLASSIFY' })
      );
    });
  });

  describe('Phase 3 Dynamic Trajectory & Standby State Reset (ALP-02, D-03, D-09, D-10)', () => {
    it('forwards dynamicModelUrl and dynamicClassesUrl in INIT only when configured', () => {
      createTestController({
        dynamicModelUrl: '/models/dynamic_jz.onnx',
        dynamicClassesUrl: '/models/dynamic_jz_classes.json',
      });

      expect(mockPostMessage).toHaveBeenCalledWith({
        type: 'INIT',
        modelUrl: '/models/alphabet_mlp.onnx',
        classesUrl: '/models/alphabet_classes.json',
        threshold: 0.70,
        dynamicModelUrl: '/models/dynamic_jz.onnx',
        dynamicClassesUrl: '/models/dynamic_jz_classes.json',
      } satisfies WorkerInMessage);
    });

    it('forwards optional handAnchors in CLASSIFY payload when defined', () => {
      const controller = createTestController();
      controller.handleWorkerMessage({ type: 'READY' });

      const tensor = new Float32Array(128);
      tensor[127] = 1.0;
      const handAnchors = new Float32Array([0, 0, 0, 0, 0.5, 0.4, 0.0, 0.25]);

      const dispatched = controller.processFrame(tensor, handAnchors);

      expect(dispatched).toBe(true);
      expect(mockPostMessage).toHaveBeenCalledWith({
        type: 'CLASSIFY',
        tensor,
        handAnchors,
      } satisfies WorkerInMessage);
    });

    it('restores INITIAL_IDLE_RESULT and dispatches RESET_TRAJECTORY on zero-presence transition from active prediction', () => {
      const controller = createTestController();
      controller.handleWorkerMessage({ type: 'READY' });

      controller.handleWorkerMessage({
        type: 'RESULT',
        result: {
          predictedLabel: 'I',
          confidence: 0.91,
          runnerUps: [{ label: 'J', probability: 0.04 }],
          isIdle: false,
          latencyMs: 2.3,
          source: 'static',
        },
      });
      mockPostMessage.mockClear();

      const emptyTensor = new Float32Array(128);
      const dispatched = controller.processFrame(emptyTensor);

      expect(dispatched).toBe(false);
      expect(controller.getResult()).toEqual(INITIAL_IDLE_RESULT);
      expect(mockPostMessage).toHaveBeenCalledTimes(1);
      expect(mockPostMessage).toHaveBeenCalledWith({
        type: 'RESET_TRAJECTORY',
      } satisfies WorkerInMessage);
    });

    it('restores INITIAL_IDLE_RESULT and dispatches RESET_TRAJECTORY on zero-presence transition from nothing / sub-threshold pose', () => {
      const controller = createTestController();
      controller.handleWorkerMessage({ type: 'READY' });

      // Simulate 'nothing' or sub-threshold idle result with non-zero confidence and runnerUps
      controller.handleWorkerMessage({
        type: 'RESULT',
        result: {
          predictedLabel: null,
          confidence: 0.55,
          runnerUps: [{ label: 'A', probability: 0.55 }],
          isIdle: true,
          latencyMs: 1.9,
          source: 'static',
        },
      });
      mockPostMessage.mockClear();

      const emptyTensor = new Float32Array(128);
      const dispatched = controller.processFrame(emptyTensor);

      expect(dispatched).toBe(false);
      expect(controller.getResult()).toEqual(INITIAL_IDLE_RESULT);
      expect(mockPostMessage).toHaveBeenCalledTimes(1);
      expect(mockPostMessage).toHaveBeenCalledWith({
        type: 'RESET_TRAJECTORY',
      } satisfies WorkerInMessage);
    });

    it('does not dispatch redundant RESET_TRAJECTORY when already at INITIAL_IDLE_RESULT', () => {
      const controller = createTestController();
      controller.handleWorkerMessage({ type: 'READY' });
      mockPostMessage.mockClear();

      const emptyTensor = new Float32Array(128);
      controller.processFrame(emptyTensor);
      controller.processFrame(emptyTensor);

      expect(mockPostMessage).not.toHaveBeenCalled();
    });

    it('supports explicit resetTrajectory() when worker is ready', () => {
      const controller = createTestController();
      controller.resetTrajectory();
      expect(mockPostMessage).not.toHaveBeenCalledWith({ type: 'RESET_TRAJECTORY' });

      controller.handleWorkerMessage({ type: 'READY' });
      controller.resetTrajectory();
      expect(mockPostMessage).toHaveBeenCalledWith({
        type: 'RESET_TRAJECTORY',
      } satisfies WorkerInMessage);
    });

    it('restores Standby state (isReady: false, error: null, INITIAL_IDLE_RESULT) on controller.reset()', () => {
      const controller = createTestController();
      controller.handleWorkerMessage({ type: 'READY' });
      controller.handleWorkerMessage({
        type: 'RESULT',
        result: {
          predictedLabel: 'Z',
          confidence: 0.94,
          runnerUps: [{ label: 'D', probability: 0.03 }],
          isIdle: false,
          latencyMs: 3.2,
          source: 'dynamic',
        },
      });
      controller.handleWorkerMessage({
        type: 'ERROR',
        error: 'Transient runtime warning',
      });
      onStateChange.mockClear();

      controller.reset();

      expect(controller.getIsReady()).toBe(false);
      expect(controller.getIsBusy()).toBe(false);
      expect(controller.getError()).toBeNull();
      expect(controller.getResult()).toEqual(INITIAL_IDLE_RESULT);
      expect(onStateChange).toHaveBeenCalledWith({
        isReady: false,
        error: null,
        result: INITIAL_IDLE_RESULT,
      });
    });
  });
});
