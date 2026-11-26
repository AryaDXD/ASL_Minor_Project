import { describe, it, expect, vi, afterEach } from 'vitest';
import React from 'react';
import { renderToString } from 'react-dom/server';
import {
  insertSpace,
  backspaceChar,
  resolveBufferShortcut,
} from '../bufferControls';
import { CommitAudioCue } from '../audioCue';
import {
  shouldProcessResultUpdate,
  useFingerspellingBuffer,
  type UseFingerspellingBufferReturn,
} from '../../hooks/useFingerspellingBuffer';
import { INITIAL_DECODER_SNAPSHOT } from '../sequenceDecoder';
import { INITIAL_IDLE_RESULT } from '../../hooks/useAlphabetClassifier';
import type { ClassificationResult } from '../../types/inference';

describe('bufferControls: buffer actions, audio cue & hook suite', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  describe('Pure buffer editing helpers (BUF-03)', () => {
    it('insertSpace appends a single space character including on empty string', () => {
      expect(insertSpace('')).toBe(' ');
      expect(insertSpace('HELLO')).toBe('HELLO ');
    });

    it('backspaceChar removes trailing character and is idempotent on empty buffer', () => {
      expect(backspaceChar('')).toBe('');
      expect(backspaceChar('A')).toBe('');
      expect(backspaceChar('HELLO ')).toBe('HELLO');
    });
  });

  describe('Focus-guarded keyboard shortcut resolver (T-03-03)', () => {
    const idleContext = {
      isEditingBuffer: false,
      isClearConfirmOpen: false,
      hasText: true,
    };

    it('maps Space, Backspace, Escape, and KeyP when no control holds focus', () => {
      expect(resolveBufferShortcut({ key: ' ', code: 'Space' }, idleContext)).toBe(
        'INSERT_SPACE'
      );
      expect(resolveBufferShortcut({ key: 'Backspace' }, idleContext)).toBe(
        'BACKSPACE'
      );
      expect(resolveBufferShortcut({ key: 'Escape' }, idleContext)).toBe(
        'REQUEST_CLEAR'
      );
      expect(resolveBufferShortcut({ key: 'p', code: 'KeyP' }, idleContext)).toBe(
        'TOGGLE_PAUSE'
      );
      expect(resolveBufferShortcut({ key: 'P' }, idleContext)).toBe(
        'TOGGLE_PAUSE'
      );
    });

    it('handles Escape statefully for empty buffer vs open clear confirmation', () => {
      expect(
        resolveBufferShortcut(
          { key: 'Escape' },
          { isEditingBuffer: false, isClearConfirmOpen: false, hasText: false }
        )
      ).toBeNull();

      expect(
        resolveBufferShortcut(
          { key: 'Escape' },
          { isEditingBuffer: false, isClearConfirmOpen: true, hasText: true }
        )
      ).toBe('CANCEL_CLEAR');
    });

    it('ignores shortcuts when Ctrl, Meta, or Alt modifiers are pressed', () => {
      expect(
        resolveBufferShortcut(
          { key: 'p', code: 'KeyP', ctrlKey: true },
          idleContext
        )
      ).toBeNull();
      expect(
        resolveBufferShortcut(
          { key: ' ', code: 'Space', metaKey: true },
          idleContext
        )
      ).toBeNull();
      expect(
        resolveBufferShortcut({ key: 'Backspace', altKey: true }, idleContext)
      ).toBeNull();
    });

    it('disables global shortcuts across INPUT, TEXTAREA, SELECT, BUTTON, and contenteditable focus', () => {
      const guardedTags = ['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON', 'input'];

      for (const activeTagName of guardedTags) {
        expect(
          resolveBufferShortcut(
            { key: ' ', code: 'Space', activeTagName },
            idleContext
          )
        ).toBeNull();
        expect(
          resolveBufferShortcut({ key: 'Backspace', activeTagName }, idleContext)
        ).toBeNull();
        expect(
          resolveBufferShortcut(
            { key: 'p', code: 'KeyP', activeTagName },
            idleContext
          )
        ).toBeNull();
        expect(
          resolveBufferShortcut({ key: 'Escape', activeTagName }, idleContext)
        ).toBeNull();
      }

      expect(
        resolveBufferShortcut(
          { key: ' ', code: 'Space', activeTagName: 'DIV', isContentEditable: true },
          idleContext
        )
      ).toBeNull();
    });

    it('passes typing through in edit mode and maps only Escape to EXIT_EDIT', () => {
      const editContext = {
        isEditingBuffer: true,
        isClearConfirmOpen: false,
        hasText: true,
      };

      expect(
        resolveBufferShortcut(
          { key: ' ', code: 'Space', activeTagName: 'TEXTAREA' },
          editContext
        )
      ).toBeNull();
      expect(
        resolveBufferShortcut(
          { key: 'Backspace', activeTagName: 'TEXTAREA' },
          editContext
        )
      ).toBeNull();
      expect(
        resolveBufferShortcut(
          { key: 'p', code: 'KeyP', activeTagName: 'TEXTAREA' },
          editContext
        )
      ).toBeNull();
      expect(
        resolveBufferShortcut(
          { key: 'Escape', activeTagName: 'TEXTAREA' },
          editContext
        )
      ).toBe('EXIT_EDIT');
    });
  });

  describe('shouldProcessResultUpdate deduplication gate', () => {
    it('rejects stale/identical ClassificationResult references across handAnchors updates and inactive states', () => {
      const resultA: ClassificationResult = {
        predictedLabel: 'A',
        confidence: 0.91,
        runnerUps: [],
        isIdle: false,
        latencyMs: 2.3,
        source: 'static',
      };
      const resultB: ClassificationResult = {
        ...resultA,
        predictedLabel: 'B',
      };

      expect(shouldProcessResultUpdate(null, resultA, true, true)).toBe(true);
      // Same ClassificationResult reference (e.g. asynchronous handAnchors re-render) -> false
      expect(shouldProcessResultUpdate(resultA, resultA, true, true)).toBe(false);
      // Fresh result object -> true
      expect(shouldProcessResultUpdate(resultA, resultB, true, true)).toBe(true);
      // Camera inactive or classifier not ready -> false
      expect(shouldProcessResultUpdate(null, resultA, false, true)).toBe(false);
      expect(shouldProcessResultUpdate(null, resultA, true, false)).toBe(false);
    });
  });

  describe('CommitAudioCue safe synthesis & fallback (D-08, T-03-04)', () => {
    it('never throws in Node / headless environments without AudioContext', () => {
      const cue = new CommitAudioCue();
      expect(() => cue.unlock()).not.toThrow();
      expect(() => cue.playCommitClick()).not.toThrow();
    });

    it('synthesizes < 40ms triangle click when AudioContext is running and catches constructor errors', () => {
      const stopSpy = vi.fn();
      const startSpy = vi.fn();
      const disconnectOscSpy = vi.fn();
      const disconnectGainSpy = vi.fn();
      const resumeSpy = vi.fn().mockResolvedValue(undefined);

      const mockOsc = {
        type: 'sine',
        frequency: {
          setValueAtTime: vi.fn(),
          exponentialRampToValueAtTime: vi.fn(),
        },
        connect: vi.fn(),
        disconnect: disconnectOscSpy,
        start: startSpy,
        stop: stopSpy,
        onended: null as null | (() => void),
      };
      const mockGain = {
        gain: {
          setValueAtTime: vi.fn(),
          linearRampToValueAtTime: vi.fn(),
          exponentialRampToValueAtTime: vi.fn(),
        },
        connect: vi.fn(),
        disconnect: disconnectGainSpy,
      };
      const mockCtx = {
        state: 'suspended' as 'suspended' | 'running',
        currentTime: 1.0,
        destination: {},
        resume: resumeSpy,
        createOscillator: vi.fn(() => mockOsc),
        createGain: vi.fn(() => mockGain),
      };

      vi.stubGlobal('window', {
        AudioContext: vi.fn(() => mockCtx),
      });

      const cue = new CommitAudioCue();
      cue.unlock();
      expect(resumeSpy).toHaveBeenCalledTimes(1);

      mockCtx.state = 'running';
      cue.playCommitClick();

      expect(mockOsc.type).toBe('triangle');
      expect(startSpy).toHaveBeenCalledWith(1.0);
      expect(stopSpy).toHaveBeenCalledWith(1.038);
      expect(1.038 - 1.0).toBeLessThan(0.04);

      mockOsc.onended?.();
      expect(disconnectOscSpy).toHaveBeenCalledTimes(1);
      expect(disconnectGainSpy).toHaveBeenCalledTimes(1);

      // Throwing AudioContext must not propagate
      vi.stubGlobal('window', {
        AudioContext: vi.fn(() => {
          throw new Error('Audio blocked');
        }),
      });
      const failingCue = new CommitAudioCue();
      expect(() => failingCue.unlock()).not.toThrow();
      expect(() => failingCue.playCommitClick()).not.toThrow();
    });
  });

  describe('useFingerspellingBuffer SSR hook probe (D-08, D-09)', () => {
    it('defaults silent, preserves Standby defaults, and calls unlock() only on false -> true toggleSound', () => {
      const unlockSpy = vi.spyOn(CommitAudioCue.prototype, 'unlock');
      let captured: UseFingerspellingBufferReturn | undefined;

      function HookProbe() {
        captured = useFingerspellingBuffer({
          result: INITIAL_IDLE_RESULT,
          isCameraActive: false,
          isClassifierReady: false,
        });
        return React.createElement('div', null, captured.bufferText);
      }

      renderToString(React.createElement(HookProbe));

      expect(captured).toBeDefined();
      expect(captured!.bufferText).toBe('');
      expect(captured!.presetId).toBe('balanced');
      expect(captured!.isPaused).toBe(false);
      expect(captured!.soundEnabled).toBe(false);
      expect(captured!.decoderSnapshot).toEqual(INITIAL_DECODER_SNAPSHOT);
      expect(unlockSpy).not.toHaveBeenCalled();

      // Transition false -> true triggers AudioContext unlock inside user gesture handler
      captured!.toggleSound();
      expect(unlockSpy).toHaveBeenCalledTimes(1);

      // Transition true -> false (muting) must NOT call unlock again
      captured!.toggleSound();
      expect(unlockSpy).toHaveBeenCalledTimes(1);
    });
  });
});
