import { useCallback, useEffect, useRef, useState } from 'react';
import { CommitAudioCue } from '../features/audioCue';
import {
  backspaceChar,
  insertSpace,
  resolveBufferShortcut,
} from '../features/bufferControls';
import {
  INITIAL_DECODER_SNAPSHOT,
  SequenceDecoder,
} from '../features/sequenceDecoder';
import type {
  ClassificationResult,
  DecoderSnapshot,
  SpeedPresetId,
} from '../types/inference';

const COMMIT_PULSE_DURATION_MS = 400;

export interface UseFingerspellingBufferOptions {
  result: ClassificationResult;
  handAnchors?: Float32Array;
  isCameraActive: boolean;
  isClassifierReady: boolean;
  isKeyboardEnabled?: boolean;
}

export interface UseFingerspellingBufferReturn {
  bufferText: string;
  setBufferText: (nextText: string) => void;
  presetId: SpeedPresetId;
  setPresetId: (presetId: SpeedPresetId) => void;
  isPaused: boolean;
  togglePause: () => void;
  soundEnabled: boolean;
  toggleSound: () => void;
  isEditing: boolean;
  setIsEditing: (editing: boolean) => void;
  isClearConfirmOpen: boolean;
  requestClear: () => void;
  confirmClear: () => void;
  cancelClear: () => void;
  justCommittedPulse: boolean;
  decoderSnapshot: DecoderSnapshot;
  handleInsertSpace: () => void;
  handleBackspace: () => void;
}

/**
 * Pure reference-deduplication gate preventing asynchronous handAnchors updates
 * from re-processing a stale ClassificationResult.
 */
export function shouldProcessResultUpdate(
  lastProcessedResult: ClassificationResult | null,
  nextResult: ClassificationResult,
  isCameraActive: boolean,
  isClassifierReady: boolean
): boolean {
  return isCameraActive && isClassifierReady && lastProcessedResult !== nextResult;
}

/**
 * React lifecycle hook coordinating SequenceDecoder temporal commits, editable
 * fingerspelling text buffer, 400ms commit pulse, opt-in sound toggle, and
 * focus-guarded window keyboard shortcuts while preserving bufferText on camera stop (D-09).
 */
export function useFingerspellingBuffer(
  options: UseFingerspellingBufferOptions
): UseFingerspellingBufferReturn {
  const {
    result,
    handAnchors,
    isCameraActive,
    isClassifierReady,
    isKeyboardEnabled = true,
  } = options;

  const [bufferText, setBufferTextState] = useState<string>('');
  const [presetId, setPresetIdState] = useState<SpeedPresetId>('balanced');
  const [isPaused, setIsPaused] = useState<boolean>(false);
  const [soundEnabled, setSoundEnabled] = useState<boolean>(false);
  const [isEditing, setIsEditingState] = useState<boolean>(false);
  const [isClearConfirmOpen, setIsClearConfirmOpen] = useState<boolean>(false);
  const [justCommittedPulse, setJustCommittedPulse] = useState<boolean>(false);
  const [decoderSnapshot, setDecoderSnapshot] = useState<DecoderSnapshot>(
    () => ({ ...INITIAL_DECODER_SNAPSHOT })
  );

  const decoderRef = useRef<SequenceDecoder | null>(null);
  if (decoderRef.current === null) {
    decoderRef.current = new SequenceDecoder('balanced');
  }
  const decoder = decoderRef.current;

  const audioCueRef = useRef<CommitAudioCue | null>(null);
  if (audioCueRef.current === null) {
    audioCueRef.current = new CommitAudioCue();
  }
  const audioCue = audioCueRef.current;

  const handAnchorsRef = useRef<Float32Array | undefined>(handAnchors);
  const soundEnabledRef = useRef<boolean>(false);
  const isPausedRef = useRef<boolean>(false);
  const lastProcessedResultRef = useRef<ClassificationResult | null>(null);
  const pulseTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const isEditingRef = useRef<boolean>(isEditing);
  isEditingRef.current = isEditing;
  const isClearConfirmOpenRef = useRef<boolean>(isClearConfirmOpen);
  isClearConfirmOpenRef.current = isClearConfirmOpen;
  const hasTextRef = useRef<boolean>(bufferText.length > 0);
  hasTextRef.current = bufferText.length > 0;

  // Keep latest anchors available via ref without triggering decoding on anchor-only updates
  useEffect(() => {
    handAnchorsRef.current = handAnchors;
  }, [handAnchors]);

  // Synchronize speed preset without invoking decoder.process
  useEffect(() => {
    decoder.setPreset(presetId);
  }, [decoder, presetId]);

  // Synchronize pause state without invoking decoder.process
  useEffect(() => {
    decoder.setPaused(isPaused);
  }, [decoder, isPaused]);

  // Cleanup active commit pulse timer on unmount
  useEffect(() => {
    return () => {
      if (pulseTimeoutRef.current !== null) {
        clearTimeout(pulseTimeoutRef.current);
        pulseTimeoutRef.current = null;
      }
    };
  }, []);

  // Process fresh classification frames; reset decoder state on camera Standby or manual edit mode while keeping bufferText (D-09, WR-01)
  useEffect(() => {
    if (!isCameraActive || !isClassifierReady || isEditing) {
      decoder.reset();
      lastProcessedResultRef.current = null;
      setDecoderSnapshot({ ...INITIAL_DECODER_SNAPSHOT });
      return;
    }

    if (
      !shouldProcessResultUpdate(
        lastProcessedResultRef.current,
        result,
        isCameraActive,
        isClassifierReady
      )
    ) {
      return;
    }

    lastProcessedResultRef.current = result;
    const nowMs =
      typeof performance !== 'undefined' ? performance.now() : Date.now();
    const snapshot = decoder.process(result, handAnchorsRef.current, nowMs);
    setDecoderSnapshot(snapshot);

    if (snapshot.committedChar && !isPausedRef.current && !isEditingRef.current) {
      const committed = snapshot.committedChar;
      setBufferTextState((prev) => prev + committed);

      if (pulseTimeoutRef.current !== null) {
        clearTimeout(pulseTimeoutRef.current);
      }
      setJustCommittedPulse(true);
      pulseTimeoutRef.current = setTimeout(() => {
        setJustCommittedPulse(false);
        pulseTimeoutRef.current = null;
      }, COMMIT_PULSE_DURATION_MS);

      if (soundEnabledRef.current) {
        audioCue.playCommitClick();
      }
    }
  }, [result, isCameraActive, isClassifierReady, isEditing, decoder, audioCue]);

  const setBufferText = useCallback((nextText: string) => {
    setBufferTextState(nextText);
    if (nextText.length === 0) {
      setIsClearConfirmOpen(false);
    }
  }, []);

  const setPresetId = useCallback(
    (nextPreset: SpeedPresetId) => {
      setPresetIdState(nextPreset);
      decoder.setPreset(nextPreset);
    },
    [decoder]
  );

  const togglePause = useCallback(() => {
    const nextPaused = !isPausedRef.current;
    isPausedRef.current = nextPaused;
    setIsPaused(nextPaused);
    decoder.setPaused(nextPaused);
    if (nextPaused) {
      setDecoderSnapshot({ ...INITIAL_DECODER_SNAPSHOT });
    }
  }, [decoder]);

  const toggleSound = useCallback(() => {
    const next = !soundEnabledRef.current;
    soundEnabledRef.current = next;
    setSoundEnabled(next);
    if (next) {
      audioCue.unlock();
    }
  }, [audioCue]);

  const setIsEditing = useCallback((editing: boolean) => {
    setIsEditingState(editing);
  }, []);

  const requestClear = useCallback(() => {
    if (!hasTextRef.current) return;
    setIsClearConfirmOpen(true);
  }, []);

  const cancelClear = useCallback(() => {
    setIsClearConfirmOpen(false);
  }, []);

  const confirmClear = useCallback(() => {
    setBufferTextState('');
    setIsClearConfirmOpen(false);
    setJustCommittedPulse(false);
    if (pulseTimeoutRef.current !== null) {
      clearTimeout(pulseTimeoutRef.current);
      pulseTimeoutRef.current = null;
    }
  }, []);

  const handleInsertSpace = useCallback(() => {
    setBufferTextState((prev) => insertSpace(prev));
  }, []);

  const handleBackspace = useCallback(() => {
    setBufferTextState((prev) => {
      const next = backspaceChar(prev);
      if (next.length === 0) {
        setIsClearConfirmOpen(false);
      }
      return next;
    });
  }, []);

  // Register focus-guarded global window keyboard shortcuts (BUF-03, T-03-03)
  useEffect(() => {
    if (typeof window === 'undefined' || !isKeyboardEnabled) return;

    const handleKeyDown = (event: KeyboardEvent) => {
      const activeEl =
        typeof document !== 'undefined'
          ? (document.activeElement as HTMLElement | null)
          : null;

      const action = resolveBufferShortcut(
        {
          key: event.key,
          code: event.code,
          ctrlKey: event.ctrlKey,
          metaKey: event.metaKey,
          altKey: event.altKey,
          activeTagName: activeEl?.tagName ?? null,
          isContentEditable: Boolean(activeEl?.isContentEditable),
        },
        {
          isEditingBuffer: isEditingRef.current,
          isClearConfirmOpen: isClearConfirmOpenRef.current,
          hasText: hasTextRef.current,
        }
      );

      if (!action) return;

      switch (action) {
        case 'INSERT_SPACE':
          event.preventDefault();
          handleInsertSpace();
          break;
        case 'BACKSPACE':
          event.preventDefault();
          handleBackspace();
          break;
        case 'REQUEST_CLEAR':
          event.preventDefault();
          requestClear();
          break;
        case 'CANCEL_CLEAR':
          event.preventDefault();
          cancelClear();
          break;
        case 'TOGGLE_PAUSE':
          event.preventDefault();
          togglePause();
          break;
        case 'EXIT_EDIT':
          event.preventDefault();
          setIsEditing(false);
          break;
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [
    isKeyboardEnabled,
    handleInsertSpace,
    handleBackspace,
    requestClear,
    cancelClear,
    togglePause,
    setIsEditing,
  ]);

  return {
    bufferText,
    setBufferText,
    presetId,
    setPresetId,
    isPaused,
    togglePause,
    soundEnabled,
    toggleSound,
    isEditing,
    setIsEditing,
    isClearConfirmOpen,
    requestClear,
    confirmClear,
    cancelClear,
    justCommittedPulse,
    decoderSnapshot,
    handleInsertSpace,
    handleBackspace,
  };
}
