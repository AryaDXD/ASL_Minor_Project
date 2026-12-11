import { useCallback, useEffect, useRef, useState } from 'react';
import { prepareClipTrajectory } from '../features/clipResampler';
import { VOCAB_REJECTION_MESSAGES } from '../features/vocabGating';
import {
  MAX_CLIP_FRAMES,
  MIN_CLIP_FRAMES,
  type VocabClassificationResult,
} from '../types/inference';
import type { ClassifyClipPayload } from './useAlphabetClassifier';

export type PushToSignStatus = 'idle' | 'recording' | 'evaluating';

export interface UsePushToSignOptions {
  enabled: boolean;
  normalizedTensor: Float32Array;
  handAnchors?: Float32Array;
  confidenceThreshold: number;
  classifyClip: (payload: ClassifyClipPayload) => boolean;
  vocabResult?: VocabClassificationResult | null;
  vocabError?: string | null;
}

export interface UsePushToSignReturn {
  status: PushToSignStatus;
  frameCount: number;
  localResult: VocabClassificationResult | null;
  startRecording: () => void;
  stopAndClassify: () => void;
  cancelRecording: () => void;
  resetLocalResult: () => void;
}

const FOCUS_GUARDED_TAGS = new Set(['INPUT', 'TEXTAREA', 'SELECT']);
const ZERO_ANCHORS = new Float32Array(8);

function createLocalRejectionResult(
  rejectionReason: 'clip_too_short' | 'insufficient_hands'
): VocabClassificationResult {
  return {
    predictedGloss: null,
    confidence: 0,
    normalizedEntropy: 1,
    runnerUps: [],
    isUnknown: true,
    rejectionReason,
    humanReason: VOCAB_REJECTION_MESSAGES[rejectionReason],
    latencyMs: 0,
  };
}

/**
 * Coordinates Hold-to-Sign clip recording (Spacebar hold or pointer press-and-hold),
 * bounded to MAX_CLIP_FRAMES=120, with local MIN_CLIP_FRAMES=6 / hand-presence gating
 * and clean cancellation on window.blur, mode switch, or camera stop (D-04, D-05, T-04-06).
 */
export function usePushToSign(options: UsePushToSignOptions): UsePushToSignReturn {
  const {
    enabled,
    normalizedTensor,
    handAnchors,
    confidenceThreshold,
    classifyClip,
    vocabResult,
    vocabError,
  } = options;

  const [status, setStatus] = useState<PushToSignStatus>('idle');
  const [frameCount, setFrameCount] = useState<number>(0);
  const [localResult, setLocalResult] = useState<VocabClassificationResult | null>(
    null
  );

  const statusRef = useRef<PushToSignStatus>('idle');
  const framesRef = useRef<Float32Array[]>([]);
  const anchorsRef = useRef<Float32Array[]>([]);
  const enabledRef = useRef<boolean>(enabled);
  enabledRef.current = enabled;
  const thresholdRef = useRef<number>(confidenceThreshold);
  thresholdRef.current = confidenceThreshold;
  const classifyClipRef = useRef(classifyClip);
  classifyClipRef.current = classifyClip;

  const cancelRecording = useCallback(() => {
    framesRef.current = [];
    anchorsRef.current = [];
    setFrameCount(0);
    statusRef.current = 'idle';
    setStatus('idle');
  }, []);

  const resetLocalResult = useCallback(() => {
    setLocalResult(null);
  }, []);

  const startRecording = useCallback(() => {
    if (!enabledRef.current || statusRef.current !== 'idle') {
      return;
    }
    framesRef.current = [];
    anchorsRef.current = [];
    setFrameCount(0);
    setLocalResult(null);
    statusRef.current = 'recording';
    setStatus('recording');
  }, []);

  const stopAndClassify = useCallback(() => {
    if (statusRef.current !== 'recording') {
      return;
    }

    const frames = framesRef.current;
    const anchors = anchorsRef.current;
    framesRef.current = [];
    anchorsRef.current = [];
    setFrameCount(0);

    const recordedFrames = frames.length;
    if (recordedFrames < MIN_CLIP_FRAMES) {
      statusRef.current = 'idle';
      setStatus('idle');
      setLocalResult(createLocalRejectionResult('clip_too_short'));
      return;
    }

    let validHandFrames = 0;
    for (let i = 0; i < recordedFrames; i++) {
      const f = frames[i];
      if (f[63] === 1.0 || f[127] === 1.0) {
        validHandFrames += 1;
      }
    }

    if (validHandFrames < MIN_CLIP_FRAMES) {
      statusRef.current = 'idle';
      setStatus('idle');
      setLocalResult(createLocalRejectionResult('insufficient_hands'));
      return;
    }

    let trajectory: Float32Array;
    try {
      trajectory = prepareClipTrajectory(frames, anchors);
    } catch {
      statusRef.current = 'idle';
      setStatus('idle');
      setLocalResult(createLocalRejectionResult('insufficient_hands'));
      return;
    }
    statusRef.current = 'evaluating';
    setStatus('evaluating');

    const dispatched = classifyClipRef.current({
      trajectory,
      recordedFrames,
      validHandFrames,
      confidenceThreshold: thresholdRef.current,
    });

    if (!dispatched) {
      statusRef.current = 'idle';
      setStatus('idle');
    }
  }, []);

  // Cancel active recording on disabled state (mode switch or camera stop)
  useEffect(() => {
    if (!enabled) {
      if (statusRef.current !== 'idle') {
        cancelRecording();
      }
      return;
    }

    if (statusRef.current === 'recording') {
      framesRef.current.push(new Float32Array(normalizedTensor));
      anchorsRef.current.push(
        handAnchors ? new Float32Array(handAnchors) : new Float32Array(ZERO_ANCHORS)
      );
      const nextCount = framesRef.current.length;
      setFrameCount(nextCount);

      if (nextCount >= MAX_CLIP_FRAMES) {
        stopAndClassify();
      }
    }
  }, [enabled, normalizedTensor, handAnchors, cancelRecording, stopAndClassify]);

  // Transition evaluating -> idle when worker emits a new vocabResult or vocabError
  useEffect(() => {
    if ((vocabResult || vocabError) && statusRef.current === 'evaluating') {
      statusRef.current = 'idle';
      setStatus('idle');
    }
  }, [vocabResult, vocabError]);

  // Focus-guarded Spacebar hold-to-sign + window.blur cancellation
  useEffect(() => {
    if (typeof window === 'undefined' || !enabled) {
      return;
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) {
        return;
      }
      if (event.code !== 'Space' && event.key !== ' ') {
        return;
      }

      const activeEl =
        typeof document !== 'undefined'
          ? (document.activeElement as HTMLElement | null)
          : null;
      const activeTag = activeEl?.tagName ? activeEl.tagName.toUpperCase() : '';
      if (FOCUS_GUARDED_TAGS.has(activeTag) || Boolean(activeEl?.isContentEditable)) {
        return;
      }

      event.preventDefault();
      startRecording();
    };

    const handleKeyUp = (event: KeyboardEvent) => {
      if (event.code !== 'Space' && event.key !== ' ') {
        return;
      }
      if (statusRef.current === 'recording') {
        event.preventDefault();
        stopAndClassify();
      }
    };

    const handleBlur = () => {
      if (statusRef.current === 'recording') {
        cancelRecording();
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    window.addEventListener('keyup', handleKeyUp);
    window.addEventListener('blur', handleBlur);

    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('keyup', handleKeyUp);
      window.removeEventListener('blur', handleBlur);
    };
  }, [enabled, startRecording, stopAndClassify, cancelRecording]);

  return {
    status,
    frameCount,
    localResult,
    startRecording,
    stopAndClassify,
    cancelRecording,
    resetLocalResult,
  };
}
