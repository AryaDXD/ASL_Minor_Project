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
        scope: 'static',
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
        scope: 'static',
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

    it.each([Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY])(
      'rejects 128-float tensor containing %s with ERROR envelope and never calls session.run (WR-03, T-03-15)',
      async (badValue) => {
        setSessionForTesting(
          {
            inputNames: ['input'],
            outputNames: ['output'],
            run: mockSessionRun,
          } as unknown as ort.InferenceSession,
          mockClasses
        );

        const badTensor = new Float32Array(128);
        badTensor[127] = 1.0; // Hand present
        badTensor[5] = badValue;

        await handleWorkerMessage({ type: 'CLASSIFY', tensor: badTensor }, mockPostMessage);

        expect(mockPostMessage).toHaveBeenCalledWith({
          type: 'ERROR',
          scope: 'static',
          error: 'Invalid tensor input: non-finite value at index 5',
        });
        expect(mockPostMessage).not.toHaveBeenCalledWith(
          expect.objectContaining({ type: 'RESULT' })
        );
        expect(mockSessionRun).not.toHaveBeenCalled();
      }
    );
  });

  describe('Dual-model dynamic J/Z trajectory lifecycle (ALP-02, D-03, D-04)', () => {
    const dynamicClasses = ['J', 'Z', 'Non-Dynamic'];

    function createPresentTensor(): Float32Array {
      const t = new Float32Array(128);
      t[127] = 1.0; // Right hand present
      return t;
    }

    function createValidAnchors(offset = 0): Float32Array {
      return new Float32Array([0, 0, 0, 0, 0.5 + offset, 0.5, 0, 0.2]);
    }

    it('initializes both static and dynamic sessions when dynamicModelUrl is supplied', async () => {
      const staticSession = {
        inputNames: ['input'],
        outputNames: ['output'],
        run: mockSessionRun,
      } as unknown as ort.InferenceSession;
      const dynSession = {
        inputNames: ['seq_input'],
        outputNames: ['dyn_output'],
        run: vi.fn(),
      } as unknown as ort.InferenceSession;

      globalThis.fetch = vi
        .fn()
        .mockResolvedValueOnce({
          ok: true,
          status: 200,
          json: vi.fn().mockResolvedValue(mockClasses),
        } as unknown as Response)
        .mockResolvedValueOnce({
          ok: true,
          status: 200,
          json: vi.fn().mockResolvedValue(dynamicClasses),
        } as unknown as Response);

      mockCreateSession
        .mockResolvedValueOnce(staticSession)
        .mockResolvedValueOnce(dynSession);

      await handleWorkerMessage(
        {
          type: 'INIT',
          modelUrl: '/models/alphabet_mlp.onnx',
          classesUrl: '/models/alphabet_classes.json',
          dynamicModelUrl: '/models/dynamic_jz.onnx',
        },
        mockPostMessage
      );

      expect(globalThis.fetch).toHaveBeenCalledTimes(2);
      expect(globalThis.fetch).toHaveBeenNthCalledWith(1, '/models/alphabet_classes.json');
      expect(globalThis.fetch).toHaveBeenNthCalledWith(2, '/models/dynamic_jz_classes.json');
      expect(mockCreateSession).toHaveBeenCalledTimes(2);
      expect(mockCreateSession).toHaveBeenNthCalledWith(2, '/models/dynamic_jz.onnx', {
        executionProviders: ['wasm'],
      });
      expect(mockPostMessage).toHaveBeenCalledWith({ type: 'READY' });

      const state = getWorkerState();
      expect(state.hasSession).toBe(true);
      expect(state.hasDynamicSession).toBe(true);
      expect(state.dynamicClasses).toEqual(dynamicClasses);
    });

    it('rejects malformed length or non-finite handAnchors with ERROR envelope (Threat T-03-09)', async () => {
      const mockDynRun = vi.fn();
      setSessionForTesting(
        {
          inputNames: ['input'],
          outputNames: ['output'],
          run: mockSessionRun,
        } as unknown as ort.InferenceSession,
        mockClasses,
        {
          inputNames: ['input'],
          outputNames: ['output'],
          run: mockDynRun,
        } as unknown as ort.InferenceSession,
        dynamicClasses
      );

      const tensor = createPresentTensor();

      // Wrong length (4 instead of 8)
      await handleWorkerMessage(
        { type: 'CLASSIFY', tensor, handAnchors: new Float32Array(4) },
        mockPostMessage
      );
      expect(mockPostMessage).toHaveBeenLastCalledWith(
        expect.objectContaining({
          type: 'ERROR',
          error: expect.stringContaining('Invalid handAnchors input: expected Float32Array of length 8'),
        })
      );

      // Non-finite NaN coordinate
      const nanAnchors = createValidAnchors();
      nanAnchors[5] = Number.NaN;
      await handleWorkerMessage(
        { type: 'CLASSIFY', tensor, handAnchors: nanAnchors },
        mockPostMessage
      );
      expect(mockPostMessage).toHaveBeenLastCalledWith(
        expect.objectContaining({
          type: 'ERROR',
          error: expect.stringContaining('non-finite'),
        })
      );

      expect(mockSessionRun).not.toHaveBeenCalled();
      expect(mockDynRun).not.toHaveBeenCalled();
      expect(getWorkerState().trajectoryActiveCount).toBe(0);
    });

    it('flushes trajectory buffer on RESET_TRAJECTORY and on zero-presence idle RESULT without source', async () => {
      const mockDynRun = vi.fn();
      setSessionForTesting(
        {
          inputNames: ['input'],
          outputNames: ['output'],
          run: mockSessionRun,
        } as unknown as ort.InferenceSession,
        mockClasses,
        {
          inputNames: ['input'],
          outputNames: ['output'],
          run: mockDynRun,
        } as unknown as ort.InferenceSession,
        dynamicClasses
      );

      // Push 3 active frames
      for (let i = 0; i < 3; i++) {
        await handleWorkerMessage(
          { type: 'CLASSIFY', tensor: createPresentTensor(), handAnchors: createValidAnchors(i * 0.01) },
          mockPostMessage
        );
      }
      expect(getWorkerState().trajectoryActiveCount).toBe(3);

      // RESET_TRAJECTORY clears buffer
      await handleWorkerMessage({ type: 'RESET_TRAJECTORY' }, mockPostMessage);
      expect(getWorkerState().trajectoryActiveCount).toBe(0);

      // Push 2 frames then trigger zero-presence tensor
      for (let i = 0; i < 2; i++) {
        await handleWorkerMessage(
          { type: 'CLASSIFY', tensor: createPresentTensor(), handAnchors: createValidAnchors(i * 0.01) },
          mockPostMessage
        );
      }
      expect(getWorkerState().trajectoryActiveCount).toBe(2);

      const zeroTensor = new Float32Array(128);
      await handleWorkerMessage({ type: 'CLASSIFY', tensor: zeroTensor }, mockPostMessage);

      expect(getWorkerState().trajectoryActiveCount).toBe(0);
      expect(mockPostMessage).toHaveBeenLastCalledWith({
        type: 'RESULT',
        result: {
          predictedLabel: null,
          confidence: 0,
          runnerUps: [],
          isIdle: true,
          latencyMs: 0,
        },
      });
      const lastResult = mockPostMessage.mock.calls.at(-1)?.[0]?.result;
      expect('source' in lastResult).toBe(false);
    });

    it('gates dynamic GRU inference until >= 10 active frames and overrides static with J/Z while flushing ring buffer', async () => {
      const staticClasses = ['I', 'D', 'A', 'nothing'];
      mockSessionRun.mockResolvedValue({
        output: {
          data: new Float32Array([5.0, 1.0, 0.5, 0.1]), // Strong static 'I'
        },
      });

      const mockDynRun = vi.fn().mockResolvedValue({
        output: {
          data: new Float32Array([6.0, 0.2, 0.1]), // High-confidence dynamic 'J' (> 0.99)
        },
      });

      setSessionForTesting(
        {
          inputNames: ['input'],
          outputNames: ['output'],
          run: mockSessionRun,
        } as unknown as ort.InferenceSession,
        staticClasses,
        {
          inputNames: ['input'],
          outputNames: ['output'],
          run: mockDynRun,
        } as unknown as ort.InferenceSession,
        dynamicClasses
      );

      // First 9 frames: dynamic session must NOT run yet (< 10 frames)
      for (let i = 0; i < 9; i++) {
        await handleWorkerMessage(
          {
            type: 'CLASSIFY',
            tensor: createPresentTensor(),
            handAnchors: createValidAnchors(i * 0.01),
          },
          mockPostMessage
        );
      }
      expect(mockDynRun).not.toHaveBeenCalled();
      expect(getWorkerState().trajectoryActiveCount).toBe(9);
      expect(mockPostMessage).toHaveBeenLastCalledWith({
        type: 'RESULT',
        result: expect.objectContaining({
          predictedLabel: 'I',
          source: 'static',
          isIdle: false,
        }),
      });

      // 10th frame: dynamic GRU runs with [1, 24, 140], overrides static 'I' -> 'J', and flushes buffer to 0
      await handleWorkerMessage(
        {
          type: 'CLASSIFY',
          tensor: createPresentTensor(),
          handAnchors: createValidAnchors(0.1),
        },
        mockPostMessage
      );

      expect(mockDynRun).toHaveBeenCalledTimes(1);
      const dynInputArg = mockDynRun.mock.calls[0][0].input as ort.Tensor;
      expect(dynInputArg.dims).toEqual([1, 24, 140]);

      expect(getWorkerState().trajectoryActiveCount).toBe(0);
      expect(mockPostMessage).toHaveBeenLastCalledWith({
        type: 'RESULT',
        result: expect.objectContaining({
          predictedLabel: 'J',
          isIdle: false,
          source: 'dynamic',
          confidence: expect.any(Number),
          runnerUps: expect.any(Array),
        }),
      });
      const dynResult = mockPostMessage.mock.calls.at(-1)?.[0]?.result;
      expect(dynResult.confidence).toBeGreaterThanOrEqual(0.8);
      expect(dynResult.runnerUps.some((r: { label: string }) => r.label === 'I')).toBe(true);
    });

    it('falls back to static prediction (source="static") when dynamic GRU predicts Non-Dynamic or falls below 0.80 gate', async () => {
      const staticClasses = ['D', 'I', 'A', 'nothing'];
      mockSessionRun.mockResolvedValue({
        output: {
          data: new Float32Array([5.0, 1.0, 0.5, 0.1]), // Strong static 'D'
        },
      });

      const mockDynRun = vi.fn().mockResolvedValue({
        output: {
          data: new Float32Array([0.1, 0.2, 6.0]), // 'Non-Dynamic'
        },
      });

      setSessionForTesting(
        {
          inputNames: ['input'],
          outputNames: ['output'],
          run: mockSessionRun,
        } as unknown as ort.InferenceSession,
        staticClasses,
        {
          inputNames: ['input'],
          outputNames: ['output'],
          run: mockDynRun,
        } as unknown as ort.InferenceSession,
        dynamicClasses
      );

      for (let i = 0; i < 10; i++) {
        await handleWorkerMessage(
          {
            type: 'CLASSIFY',
            tensor: createPresentTensor(),
            handAnchors: createValidAnchors(i * 0.002),
          },
          mockPostMessage
        );
      }

      expect(mockDynRun).toHaveBeenCalledTimes(1);
      expect(getWorkerState().trajectoryActiveCount).toBe(10);
      expect(mockPostMessage).toHaveBeenLastCalledWith({
        type: 'RESULT',
        result: expect.objectContaining({
          predictedLabel: 'D',
          isIdle: false,
          source: 'static',
        }),
      });

      // Now test 'Z' below 0.80 gate (e.g. prob ~0.55) when currentThreshold is 0.70 -> gate is 0.80
      mockDynRun.mockResolvedValueOnce({
        output: {
          data: new Float32Array([0.1, 1.0, 0.7]), // softmax([0.1, 1.0, 0.7]) -> Z ~ 0.45 (< 0.80)
        },
      });

      await handleWorkerMessage(
        {
          type: 'CLASSIFY',
          tensor: createPresentTensor(),
          handAnchors: createValidAnchors(0.03),
        },
        mockPostMessage
      );

      expect(getWorkerState().trajectoryActiveCount).toBe(11);
      expect(mockPostMessage).toHaveBeenLastCalledWith({
        type: 'RESULT',
        result: expect.objectContaining({
          predictedLabel: 'D',
          source: 'static',
        }),
      });
    });
  });

  describe('Isolated Vocabulary WLASL100 lifecycle (INIT_VOCAB & CLASSIFY_CLIP)', () => {
    const vocabClasses = ['book', 'drink', 'computer', 'before', 'chair'];

    it('lazily initializes vocabSession on INIT_VOCAB and emits VOCAB_READY', async () => {
      const mockVocabSession = {
        inputNames: ['input'],
        outputNames: ['output'],
        run: vi.fn(),
      } as unknown as ort.InferenceSession;

      globalThis.fetch = vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: vi.fn().mockResolvedValue(vocabClasses),
      } as unknown as Response);
      mockCreateSession.mockResolvedValueOnce(mockVocabSession);

      await handleWorkerMessage(
        {
          type: 'INIT_VOCAB',
          vocabModelUrl: '/models/wlasl100_bigru.onnx',
        },
        mockPostMessage
      );

      expect(globalThis.fetch).toHaveBeenCalledWith('/models/wlasl100_classes.json');
      expect(mockCreateSession).toHaveBeenCalledWith('/models/wlasl100_bigru.onnx', {
        executionProviders: ['wasm'],
      });
      expect(mockPostMessage).toHaveBeenCalledWith({ type: 'VOCAB_READY' });

      const state = getWorkerState();
      expect(state.hasVocabSession).toBe(true);
      expect(state.vocabClasses).toEqual(vocabClasses);
      expect(state.hasSession).toBe(false);
    });

    it('classifies a valid 32*140=4480 trajectory into an accepted VOCAB_RESULT', async () => {
      const mockVocabRun = vi.fn().mockResolvedValue({
        output: {
          data: new Float32Array([6.0, 0.5, 0.2, 0.1, 0.0]), // 'book' >> others
        },
      });
      setSessionForTesting(
        null,
        [],
        null,
        [],
        {
          inputNames: ['input'],
          outputNames: ['output'],
          run: mockVocabRun,
        } as unknown as ort.InferenceSession,
        vocabClasses
      );

      const trajectory = new Float32Array(32 * 140).fill(0.1);
      await handleWorkerMessage(
        {
          type: 'CLASSIFY_CLIP',
          trajectory,
          recordedFrames: 28,
          validHandFrames: 26,
        },
        mockPostMessage
      );

      expect(mockVocabRun).toHaveBeenCalledTimes(1);
      const vocabInput = mockVocabRun.mock.calls[0][0].input as ort.Tensor;
      expect(vocabInput.dims).toEqual([1, 32, 140]);

      expect(mockPostMessage).toHaveBeenLastCalledWith({
        type: 'VOCAB_RESULT',
        result: expect.objectContaining({
          predictedGloss: 'book',
          isUnknown: false,
          rejectionReason: null,
          humanReason: null,
          confidence: expect.any(Number),
          normalizedEntropy: expect.any(Number),
        }),
      });
    });

    it('returns Unknown / Other VOCAB_RESULT when OOD gating rejects ambiguous/low-confidence logits', async () => {
      const mockVocabRun = vi.fn().mockResolvedValue({
        output: {
          // Near-uniform logits -> low confidence & high entropy
          data: new Float32Array([1.0, 0.95, 0.9, 0.85, 0.8]),
        },
      });
      setSessionForTesting(
        null,
        [],
        null,
        [],
        {
          inputNames: ['input'],
          outputNames: ['output'],
          run: mockVocabRun,
        } as unknown as ort.InferenceSession,
        vocabClasses
      );

      const trajectory = new Float32Array(32 * 140).fill(0.2);
      await handleWorkerMessage(
        {
          type: 'CLASSIFY_CLIP',
          trajectory,
          recordedFrames: 24,
          validHandFrames: 24,
        },
        mockPostMessage
      );

      expect(mockVocabRun).toHaveBeenCalledTimes(1);
      expect(mockPostMessage).toHaveBeenLastCalledWith({
        type: 'VOCAB_RESULT',
        result: expect.objectContaining({
          predictedGloss: null,
          isUnknown: true,
          rejectionReason: 'low_confidence',
          humanReason: expect.stringContaining('Confidence below threshold'),
        }),
      });
    });

    it.each([
      { name: 'wrong length (1000)', trajectory: new Float32Array(1000) },
      {
        name: 'NaN element',
        trajectory: (() => {
          const arr = new Float32Array(4480);
          arr[123] = Number.NaN;
          return arr;
        })(),
      },
      {
        name: 'Infinity element',
        trajectory: (() => {
          const arr = new Float32Array(4480);
          arr[4479] = Number.POSITIVE_INFINITY;
          return arr;
        })(),
      },
    ])(
      'rejects malformed or non-finite CLASSIFY_CLIP trajectory ($name) with ERROR without calling vocabSession.run (T-04-04)',
      async ({ trajectory }) => {
        const mockVocabRun = vi.fn();
        setSessionForTesting(
          null,
          [],
          null,
          [],
          {
            inputNames: ['input'],
            outputNames: ['output'],
            run: mockVocabRun,
          } as unknown as ort.InferenceSession,
          vocabClasses
        );

        await handleWorkerMessage(
          {
            type: 'CLASSIFY_CLIP',
            trajectory,
            recordedFrames: 24,
            validHandFrames: 24,
          },
          mockPostMessage
        );

        expect(mockPostMessage).toHaveBeenCalledWith(
          expect.objectContaining({
            type: 'ERROR',
            error: expect.stringContaining('Invalid trajectory input'),
          })
        );
        expect(mockVocabRun).not.toHaveBeenCalled();
      }
    );
  });

  describe('WR-02 & WR-03: NaN logit guard, unrounded threshold, and payload validation', () => {
    it('maps NaN logits to idle and rejects 0.696 against 0.70 threshold', async () => {
      const { rankCandidates, softmax } = await import('../inference.worker');

      const nanProbs = softmax(new Float32Array([Number.NaN, 1.0]));
      const nanRanked = rankCandidates(nanProbs, ['A', 'B'], 0.70);
      expect(nanRanked.isIdle).toBe(true);
      expect(nanRanked.confidence).toBe(0);

      const borderRanked = rankCandidates(new Float32Array([0.696, 0.304]), ['A', 'B'], 0.70);
      expect(borderRanked.confidence).toBe(0.7);
      expect(borderRanked.isIdle).toBe(true);
    });

    it('emits ERROR for malformed null/non-object worker payloads', async () => {
      await handleWorkerMessage(null as unknown as WorkerInMessage, mockPostMessage);
      expect(mockPostMessage).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'ERROR',
          error: 'Invalid worker message payload',
        })
      );
    });
  });
});
