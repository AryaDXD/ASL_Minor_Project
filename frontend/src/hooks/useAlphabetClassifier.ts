import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  ClassificationResult,
  VocabClassificationResult,
  WorkerInMessage,
  WorkerOutMessage,
} from '../types/inference';
import { DEFAULT_SENSITIVITY_THRESHOLD } from '../types/inference';

export interface UseAlphabetClassifierOptions {
  modelUrl?: string;
  classesUrl?: string;
  dynamicModelUrl?: string;
  dynamicClassesUrl?: string;
  handAnchors?: Float32Array;
  threshold?: number;
  enabled?: boolean;
  pauseAlphabetInference?: boolean;
}

export interface ClassifyClipPayload {
  trajectory: Float32Array;
  recordedFrames: number;
  validHandFrames: number;
  confidenceThreshold?: number;
  entropyThreshold?: number;
}

export interface VocabStateSnapshot {
  vocabReady: boolean;
  vocabError: string | null;
  vocabResult: VocabClassificationResult | null;
}

export interface UseAlphabetClassifierReturn {
  isReady: boolean;
  error: string | null;
  result: ClassificationResult;
  vocabReady: boolean;
  vocabError: string | null;
  vocabResult: VocabClassificationResult | null;
  initVocab: (vocabModelUrl?: string, vocabClassesUrl?: string) => void;
  classifyClip: (payload: ClassifyClipPayload) => boolean;
  clearVocabResult: () => void;
}

export const INITIAL_IDLE_RESULT: ClassificationResult = {
  predictedLabel: null,
  confidence: 0,
  runnerUps: [],
  isIdle: true,
  latencyMs: 0,
};

/**
 * Controller class managing Web Worker communication, drop-frame backpressure (Decision D-08),
 * hardware zero-presence bypass (Decision D-05), and threshold synchronization (Decision D-04).
 * Decoupled from React DOM rendering for high-reliability unit testability and UI thread safety.
 */
export class AlphabetClassifierController {
  private worker: Worker | null = null;
  private isBusy = false;
  private isReady = false;
  private currentThreshold: number;
  private modelUrl: string;
  private classesUrl: string;
  private dynamicModelUrl?: string;
  private dynamicClassesUrl?: string;
  private onStateChange?: (state: {
    isReady: boolean;
    error: string | null;
    result: ClassificationResult;
  }) => void;
  private onVocabStateChange?: (state: VocabStateSnapshot) => void;
  private currentResult: ClassificationResult = { ...INITIAL_IDLE_RESULT };
  private currentError: string | null = null;
  private vocabReady = false;
  private vocabError: string | null = null;
  private vocabResult: VocabClassificationResult | null = null;
  private vocabInitPending = false;
  private isVocabBusy = false;
  private frameEpoch = 0;
  private inFlightEpoch = 0;

  constructor(
    options: UseAlphabetClassifierOptions = {},
    workerFactory?: () => Worker,
    onStateChange?: (state: {
      isReady: boolean;
      error: string | null;
      result: ClassificationResult;
    }) => void,
    onVocabStateChange?: (state: VocabStateSnapshot) => void
  ) {
    this.currentThreshold = options.threshold ?? DEFAULT_SENSITIVITY_THRESHOLD;
    this.modelUrl = options.modelUrl ?? '/models/alphabet_mlp.onnx';
    this.classesUrl = options.classesUrl ?? '/models/alphabet_classes.json';
    this.dynamicModelUrl = options.dynamicModelUrl;
    this.dynamicClassesUrl = options.dynamicClassesUrl;
    this.onStateChange = onStateChange;
    this.onVocabStateChange = onVocabStateChange;

    if (options.enabled !== false && workerFactory) {
      this.initWorker(workerFactory);
    }
  }

  public initWorker(workerFactory: () => Worker) {
    try {
      this.worker = workerFactory();
      this.worker.onmessage = (e: MessageEvent<WorkerOutMessage>) =>
        this.handleWorkerMessage(e.data);
      this.worker.onerror = (e: ErrorEvent) => this.handleWorkerError(e);

      const initMessage: WorkerInMessage = {
        type: 'INIT',
        modelUrl: this.modelUrl,
        classesUrl: this.classesUrl,
        threshold: this.currentThreshold,
        ...(this.dynamicModelUrl !== undefined
          ? { dynamicModelUrl: this.dynamicModelUrl }
          : {}),
        ...(this.dynamicClassesUrl !== undefined
          ? { dynamicClassesUrl: this.dynamicClassesUrl }
          : {}),
      };
      this.worker.postMessage(initMessage);
    } catch (err) {
      this.currentError = err instanceof Error ? err.message : String(err);
      this.notify();
    }
  }

  public handleWorkerMessage(msg: WorkerOutMessage) {
    if (msg.type === 'READY') {
      this.isReady = true;
      this.currentError = null;
      // WR-02 Fix: synchronize current threshold if altered before READY
      if (this.worker && this.currentThreshold !== DEFAULT_SENSITIVITY_THRESHOLD) {
        this.worker.postMessage({
          type: 'SET_THRESHOLD',
          threshold: this.currentThreshold,
        } satisfies WorkerInMessage);
      }
      this.notify();
    } else if (msg.type === 'RESULT') {
      this.isBusy = false;
      if (this.inFlightEpoch !== this.frameEpoch) {
        return;
      }
      this.currentError = null; // WR-01 Fix: clear transient error on successful result
      this.currentResult = msg.result;
      this.notify();
    } else if (msg.type === 'VOCAB_READY') {
      this.vocabInitPending = false;
      this.vocabReady = true;
      this.vocabError = null;
      this.notifyVocab();
    } else if (msg.type === 'VOCAB_RESULT') {
      this.isVocabBusy = false;
      this.vocabError = null;
      this.vocabResult = msg.result;
      this.notifyVocab();
    } else if (msg.type === 'ERROR') {
      if (msg.scope === 'vocab') {
        this.vocabInitPending = false;
        this.isVocabBusy = false;
        this.vocabError = msg.error;
        this.notifyVocab();
      } else if (msg.scope === 'static') {
        this.isBusy = false;
        this.currentError = msg.error;
        this.notify();
      } else {
        this.isBusy = false;
        if (this.vocabInitPending || this.isVocabBusy) {
          this.vocabInitPending = false;
          this.isVocabBusy = false;
          this.vocabError = msg.error;
          this.notifyVocab();
        } else {
          this.currentError = msg.error;
          this.notify();
        }
      }
    }
  }

  public handleWorkerError(e: ErrorEvent) {
    this.isBusy = false;
    this.vocabInitPending = false;
    this.isVocabBusy = false;
    this.currentError = e.message || 'Worker runtime error';
    this.notify();
    this.notifyVocab();
  }

  public setThreshold(threshold: number) {
    if (this.currentThreshold === threshold) return;
    this.currentThreshold = threshold;
    if (this.worker && this.isReady) {
      this.worker.postMessage({
        type: 'SET_THRESHOLD',
        threshold,
      } satisfies WorkerInMessage);
    }
  }

  public resetTrajectory() {
    if (this.worker && this.isReady) {
      this.worker.postMessage({
        type: 'RESET_TRAJECTORY',
      } satisfies WorkerInMessage);
    }
  }

  public reset() {
    this.frameEpoch += 1;
    this.isBusy = false;
    this.isReady = false;
    this.currentError = null;
    this.currentResult = { ...INITIAL_IDLE_RESULT };
    this.vocabReady = false;
    this.vocabError = null;
    this.vocabResult = null;
    this.vocabInitPending = false;
    this.isVocabBusy = false;
    this.notify();
    this.notifyVocab();
  }

  public initVocab(
    vocabModelUrl = '/models/wlasl100_classifier.onnx',
    vocabClassesUrl = '/models/wlasl100_classes.json'
  ) {
    if (!this.worker || !this.isReady || this.vocabReady || this.vocabInitPending) {
      return;
    }
    this.vocabInitPending = true;
    this.vocabError = null;
    this.worker.postMessage({
      type: 'INIT_VOCAB',
      vocabModelUrl,
      vocabClassesUrl,
    } satisfies WorkerInMessage);
  }

  public classifyClip(payload: ClassifyClipPayload): boolean {
    if (!this.worker || !this.isReady || !this.vocabReady || this.isVocabBusy) {
      return false;
    }
    this.isVocabBusy = true;
    this.vocabError = null;
    this.worker.postMessage({
      type: 'CLASSIFY_CLIP',
      trajectory: payload.trajectory,
      recordedFrames: payload.recordedFrames,
      validHandFrames: payload.validHandFrames,
      ...(payload.confidenceThreshold !== undefined
        ? { confidenceThreshold: payload.confidenceThreshold }
        : {}),
      ...(payload.entropyThreshold !== undefined
        ? { entropyThreshold: payload.entropyThreshold }
        : {}),
    } satisfies WorkerInMessage);
    return true;
  }

  public clearVocabResult() {
    this.vocabResult = null;
    this.vocabError = null;
    this.notifyVocab();
  }

  /**
   * Evaluates landmark tensor through non-blocking drop-frame backpressure and zero-presence bypass.
   * Returns true if frame was dispatched to Web Worker, false if bypassed or dropped.
   */
  public processFrame(tensor: Float32Array, handAnchors?: Float32Array): boolean {
    if (!this.isReady || !this.worker) {
      return false;
    }

    if (!tensor || tensor.length !== 128) {
      return false;
    }

    // Decision D-05: Main-thread instant hardware zero-presence bypass
    const slot0Present = tensor[63] === 1.0;
    const slot1Present = tensor[127] === 1.0;

    if (!slot0Present && !slot1Present) {
      this.frameEpoch += 1;
      if (!this.currentResult.isIdle || this.currentResult.confidence > 0) {
        this.currentResult = { ...INITIAL_IDLE_RESULT };
        this.notify();
        this.resetTrajectory();
      }
      return false; // Bypassed worker dispatch
    }

    // Decision D-08: Non-blocking drop-frame backpressure
    if (this.isBusy) {
      return false; // Dropped frame because worker is busy evaluating
    }

    this.isBusy = true;
    this.inFlightEpoch = this.frameEpoch;
    const classifyMessage: WorkerInMessage =
      handAnchors !== undefined
        ? { type: 'CLASSIFY', tensor, handAnchors }
        : { type: 'CLASSIFY', tensor };
    this.worker.postMessage(classifyMessage);
    return true; // Dispatched to worker
  }

  public terminate() {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.isBusy = false;
    this.isReady = false;
    this.vocabReady = false;
    this.vocabInitPending = false;
    this.isVocabBusy = false;
  }

  public getIsBusy(): boolean {
    return this.isBusy;
  }

  public getIsReady(): boolean {
    return this.isReady;
  }

  public getResult(): ClassificationResult {
    return this.currentResult;
  }

  public getError(): string | null {
    return this.currentError;
  }

  public getVocabReady(): boolean {
    return this.vocabReady;
  }

  public getVocabError(): string | null {
    return this.vocabError;
  }

  public getVocabResult(): VocabClassificationResult | null {
    return this.vocabResult;
  }

  private notify() {
    if (this.onStateChange) {
      this.onStateChange({
        isReady: this.isReady,
        error: this.currentError,
        result: this.currentResult,
      });
    }
  }

  private notifyVocab() {
    if (this.onVocabStateChange) {
      this.onVocabStateChange({
        vocabReady: this.vocabReady,
        vocabError: this.vocabError,
        vocabResult: this.vocabResult,
      });
    }
  }
}

/**
 * React hook coordinating the alphabet classifier Web Worker.
 * Mitigates T-02-05 via non-blocking drop-frame backpressure (Decision D-08),
 * enforces hardware zero-presence bypass (Decision D-05), and dynamic threshold syncing (Decision D-04).
 */
export function useAlphabetClassifier(
  normalizedTensor: Float32Array,
  options: UseAlphabetClassifierOptions = {}
): UseAlphabetClassifierReturn {
  const {
    modelUrl = '/models/alphabet_mlp.onnx',
    classesUrl = '/models/alphabet_classes.json',
    dynamicModelUrl = '/models/dynamic_jz.onnx',
    dynamicClassesUrl = '/models/dynamic_jz_classes.json',
    handAnchors,
    threshold = DEFAULT_SENSITIVITY_THRESHOLD,
    enabled = true,
    pauseAlphabetInference = false,
  } = options;

  const [state, setState] = useState<{
    isReady: boolean;
    error: string | null;
    result: ClassificationResult;
  }>({
    isReady: false,
    error: null,
    result: { ...INITIAL_IDLE_RESULT },
  });

  const [vocabState, setVocabState] = useState<VocabStateSnapshot>({
    vocabReady: false,
    vocabError: null,
    vocabResult: null,
  });

  const controllerRef = useRef<AlphabetClassifierController | null>(null);

  useEffect(() => {
    if (!enabled) {
      setState({
        isReady: false,
        error: null,
        result: { ...INITIAL_IDLE_RESULT },
      });
      setVocabState({
        vocabReady: false,
        vocabError: null,
        vocabResult: null,
      });
      return;
    }

    const controller = new AlphabetClassifierController(
      {
        modelUrl,
        classesUrl,
        dynamicModelUrl,
        dynamicClassesUrl,
        threshold,
        enabled,
      },
      () =>
        new Worker(new URL('../workers/inference.worker.ts', import.meta.url), {
          type: 'module',
        }),
      (newState) => setState({ ...newState }),
      (newVocabState) => setVocabState({ ...newVocabState })
    );

    controllerRef.current = controller;

    return () => {
      controller.terminate();
      controllerRef.current = null;
      setState({
        isReady: false,
        error: null,
        result: { ...INITIAL_IDLE_RESULT },
      });
      setVocabState({
        vocabReady: false,
        vocabError: null,
        vocabResult: null,
      });
    };
  }, [enabled, modelUrl, classesUrl, dynamicModelUrl, dynamicClassesUrl]);

  useEffect(() => {
    controllerRef.current?.setThreshold(threshold);
  }, [threshold]);

  useEffect(() => {
    if (!enabled || pauseAlphabetInference || !controllerRef.current) return;
    controllerRef.current.processFrame(normalizedTensor, handAnchors);
  }, [normalizedTensor, handAnchors, enabled, pauseAlphabetInference]);

  const initVocab = useCallback(
    (
      vocabModelUrl = '/models/wlasl100_classifier.onnx',
      vocabClassesUrl = '/models/wlasl100_classes.json'
    ) => {
      controllerRef.current?.initVocab(vocabModelUrl, vocabClassesUrl);
    },
    []
  );

  const classifyClip = useCallback((payload: ClassifyClipPayload): boolean => {
    if (!controllerRef.current) return false;
    return controllerRef.current.classifyClip(payload);
  }, []);

  const clearVocabResult = useCallback(() => {
    controllerRef.current?.clearVocabResult();
  }, []);

  return {
    isReady: state.isReady,
    error: state.error,
    result: state.result,
    vocabReady: vocabState.vocabReady,
    vocabError: vocabState.vocabError,
    vocabResult: vocabState.vocabResult,
    initVocab,
    classifyClip,
    clearVocabResult,
  };
}
