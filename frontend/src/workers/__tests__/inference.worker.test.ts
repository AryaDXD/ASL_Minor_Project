import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import * as ort from 'onnxruntime-web';
import {
  handleWorkerMessage,
  resetWorkerState,
  setSessionForTesting,
  getWorkerState,
} from '../inference.worker';
import type { WorkerInMessage, WorkerOutMessage } from '../../types/inference';

// Mock onnxruntime-web
vi.mock('onnxruntime-web', async () => {
  const actual = await vi.importActual<typeof import('onnxruntime-web')>('onnxruntime-web');
  const mockCreate = vi.fn();
  return {
    ...actual,
    env: {
      wasm: {
        wasmPaths: '/wasm/',
        numThreads: 1,
      },
    },
    InferenceSession: {
      create: mockCreate,
    },
    Tensor: actual.Tensor,
  };
});

describe('inference.worker lifecycle and protocol', () => {
  const mockClasses = ['A', 'B', 'C', 'nothing'];
  let mockPostMessage: ReturnType<typeof vi.fn>;
  let mockSessionRun: ReturnType<typeof vi.fn>;
  let mockCreateSession: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    vi.clearAllMocks();
    resetWorkerState();
    mockPostMessage = vi.fn();

    // Default fetch mock for classes JSON
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: vi.fn().mockResolvedValue(mockClasses),
    } as unknown as Response);

    // Default session mock
    mockSessionRun = vi.fn().mockResolvedValue({
      output: {
        data: new Float32Array([5.0, 1.0, 0.5, 0.1]),
      },
    });

    mockCreateSession = vi.mocked(ort.InferenceSession.create);
    mockCreateSession.mockResolvedValue({
      inputNames: ['input'],
      outputNames: ['output'],
      run: mockSessionRun,
    } as unknown as ort.InferenceSession);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    resetWorkerState();
  });

  it('configures ONNX Runtime Web WASM paths and single-thread SIMD (DEP-01, Pitfall 1)', () => {
    expect(ort.env.wasm.wasmPaths).toBe('/wasm/');
    expect(ort.env.wasm.numThreads).toBe(1);
  });

  describe('INIT lifecycle', () => {
    it('successfully instantiates session and emits READY on valid INIT message', async () => {
      const initMsg: WorkerInMessage = {
        type: 'INIT',
        modelUrl: '/models/alphabet_mlp.onnx',
        classesUrl: '/models/alphabet_classes.json',
        threshold: 0.75,
      };

      await handleWorkerMessage(initMsg, mockPostMessage);

      expect(globalThis.fetch).toHaveBeenCalledWith('/models/alphabet_classes.json');
      expect(mockCreateSession).toHaveBeenCalledWith('/models/alphabet_mlp.onnx', {
        executionProviders: ['wasm'],
      });
      expect(mockPostMessage).toHaveBeenCalledWith({ type: 'READY' } satisfies WorkerOutMessage);

      const state = getWorkerState();
      expect(state.hasSession).toBe(true);
      expect(state.classes).toEqual(mockClasses);
      expect(state.currentThreshold).toBe(0.75);
    });

    it('uses default classesUrl and default threshold when omitted in INIT', async () => {
      const initMsg: WorkerInMessage = {
        type: 'INIT',
        modelUrl: '/models/alphabet_mlp.onnx',
      };

      await handleWorkerMessage(initMsg, mockPostMessage);

      expect(globalThis.fetch).toHaveBeenCalledWith('/models/alphabet_classes.json');
      expect(mockPostMessage).toHaveBeenCalledWith({ type: 'READY' });
      expect(getWorkerState().currentThreshold).toBe(0.70);
    });

    it('emits ERROR message if fetch for classes fails', async () => {
      globalThis.fetch = vi.fn().mockResolvedValue({
        ok: false,
        status: 404,
      } as unknown as Response);

      const initMsg: WorkerInMessage = {
        type: 'INIT',
        modelUrl: '/models/alphabet_mlp.onnx',
      };

      await handleWorkerMessage(initMsg, mockPostMessage);

      expect(mockPostMessage).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'ERROR',
          error: expect.stringContaining('Failed to load classes'),
        })
      );
      expect(getWorkerState().hasSession).toBe(false);
    });

    it('emits ERROR message if InferenceSession.create fails', async () => {
      mockCreateSession.mockRejectedValue(new Error('WASM compilation failed'));

      const initMsg: WorkerInMessage = {
        type: 'INIT',
        modelUrl: '/models/invalid.onnx',
      };

      await handleWorkerMessage(initMsg, mockPostMessage);

      expect(mockPostMessage).toHaveBeenCalledWith({
        type: 'ERROR',
        error: 'WASM compilation failed',
      });
      expect(getWorkerState().hasSession).toBe(false);
    });
  });

  describe('SET_THRESHOLD lifecycle', () => {
    it('updates currentThreshold state dynamically per Decision D-04', async () => {
      await handleWorkerMessage({ type: 'SET_THRESHOLD', threshold: 0.85 }, mockPostMessage);
      expect(getWorkerState().currentThreshold).toBe(0.85);
    });
  });

  describe('CLASSIFY error handling', () => {
    it('emits ERROR if CLASSIFY received before INIT session is created', async () => {
      const tensor = new Float32Array(128);
      await handleWorkerMessage({ type: 'CLASSIFY', tensor }, mockPostMessage);

      expect(mockPostMessage).toHaveBeenCalledWith({
        type: 'ERROR',
        error: 'Inference session not initialized',
      });
    });

    it('validates tensor input length and emits ERROR if malformed (Threat T-02-04)', async () => {
      // Set mock session
      setSessionForTesting(
        {
          inputNames: ['input'],
          outputNames: ['output'],
          run: mockSessionRun,
        } as unknown as ort.InferenceSession,
        mockClasses
      );

      const invalidTensor = new Float32Array(64); // not 128
      await handleWorkerMessage({ type: 'CLASSIFY', tensor: invalidTensor }, mockPostMessage);

      expect(mockPostMessage).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'ERROR',
          error: expect.stringContaining('Invalid tensor input: expected Float32Array of length 128'),
        })
      );
      expect(mockSessionRun).not.toHaveBeenCalled();
    });
  });
});
