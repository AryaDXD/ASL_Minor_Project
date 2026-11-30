import { describe, it, expect, vi, afterEach } from 'vitest';
import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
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

  describe('useFingerspellingBuffer runtime lifecycle (WR-01, WR-04, P3)', () => {
    function createMinimalDomContainer() {
      const makeNode = (nodeType: number, tagName?: string): any => {
        const node: any = {
          nodeType,
          tagName,
          nodeName: tagName ?? (nodeType === 3 ? '#text' : '#comment'),
          childNodes: [],
          firstChild: null,
          nextSibling: null,
          parentNode: null,
          style: {},
          textContent: '',
          nodeValue: '',
          setAttribute: vi.fn(),
          removeAttribute: vi.fn(),
          addEventListener: vi.fn(),
          removeEventListener: vi.fn(),
          appendChild(child: any) {
            child.parentNode = this;
            if (this.childNodes.length > 0) {
              this.childNodes[this.childNodes.length - 1].nextSibling = child;
            }
            this.childNodes.push(child);
            this.firstChild = this.childNodes[0] ?? null;
            return child;
          },
          insertBefore(child: any, ref: any) {
            if (!ref) return this.appendChild(child);
            const idx = this.childNodes.indexOf(ref);
            if (idx === -1) return this.appendChild(child);
            child.parentNode = this;
            this.childNodes.splice(idx, 0, child);
            for (let i = 0; i < this.childNodes.length; i++) {
              this.childNodes[i].nextSibling = this.childNodes[i + 1] ?? null;
            }
            this.firstChild = this.childNodes[0] ?? null;
            return child;
          },
          removeChild(child: any) {
            const idx = this.childNodes.indexOf(child);
            if (idx !== -1) {
              this.childNodes.splice(idx, 1);
              child.parentNode = null;
              for (let i = 0; i < this.childNodes.length; i++) {
                this.childNodes[i].nextSibling = this.childNodes[i + 1] ?? null;
              }
              this.firstChild = this.childNodes[0] ?? null;
            }
            return child;
          },
        };
        return node;
      };

      const mockDocument: any = {
        nodeType: 9,
        activeElement: null,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        createElement: (tag: string) => {
          const el = makeNode(1, tag.toUpperCase());
          el.ownerDocument = mockDocument;
          return el;
        },
        createTextNode: (text: string) => {
          const txt = makeNode(3);
          txt.textContent = text;
          txt.nodeValue = text;
          txt.ownerDocument = mockDocument;
          return txt;
        },
        createComment: (text: string) => {
          const cmt = makeNode(8);
          cmt.textContent = text;
          cmt.ownerDocument = mockDocument;
          return cmt;
        },
        createDocumentFragment: () => {
          const frag = makeNode(11);
          frag.ownerDocument = mockDocument;
          return frag;
        },
      };

      const container = mockDocument.createElement('div');
      vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
      vi.stubGlobal('document', mockDocument);
      vi.stubGlobal('window', {
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        HTMLIFrameElement: function HTMLIFrameElement() {},
        HTMLElement: function HTMLElement() {},
      });
      return container as HTMLElement;
    }

    function makeFrameResult(label: string): ClassificationResult {
      return {
        predictedLabel: label,
        confidence: 0.94,
        runnerUps: [],
        isIdle: false,
        latencyMs: 2.1,
        source: 'static',
      };
    }

    it('suppresses live commits and resets decoderSnapshot while isEditing is true (WR-01)', () => {
      const container = createMinimalDomContainer();
      const root = createRoot(container);
      let hookState!: UseFingerspellingBufferReturn;
      let fakeNow = 0;
      vi.spyOn(performance, 'now').mockImplementation(() => fakeNow);

      function Harness(props: {
        result: ClassificationResult;
        isCameraActive: boolean;
        isClassifierReady: boolean;
      }) {
        hookState = useFingerspellingBuffer(props);
        return React.createElement('div', null, hookState.bufferText);
      }

      act(() => {
        root.render(
          React.createElement(Harness, {
            result: INITIAL_IDLE_RESULT,
            isCameraActive: true,
            isClassifierReady: true,
          })
        );
      });

      // Commit 'A' via 5 sustained frames across >= 375ms (after initial idle vote ages out)
      for (const t of [1000, 1100, 1200, 1300, 1400]) {
        fakeNow = t;
        act(() => {
          root.render(
            React.createElement(Harness, {
              result: makeFrameResult('A'),
              isCameraActive: true,
              isClassifierReady: true,
            })
          );
        });
      }
      expect(hookState.bufferText).toBe('A');

      // Enter manual edit mode -> decoderSnapshot resets immediately
      act(() => {
        hookState.setIsEditing(true);
      });
      expect(hookState.isEditing).toBe(true);
      expect(hookState.decoderSnapshot).toEqual(INITIAL_DECODER_SNAPSHOT);

      // Feed sustained 'B' frames while isEditing is true -> must not commit
      for (const t of [2000, 2100, 2200, 2300, 2400]) {
        fakeNow = t;
        act(() => {
          root.render(
            React.createElement(Harness, {
              result: makeFrameResult('B'),
              isCameraActive: true,
              isClassifierReady: true,
            })
          );
        });
      }
      expect(hookState.bufferText).toBe('A');
      expect(hookState.decoderSnapshot).toEqual(INITIAL_DECODER_SNAPSHOT);

      act(() => {
        root.unmount();
      });
    });

    it('guards requestClear on non-empty buffer and auto-closes isClearConfirmOpen when emptied (WR-04)', () => {
      const container = createMinimalDomContainer();
      const root = createRoot(container);
      let hookState!: UseFingerspellingBufferReturn;

      function Harness() {
        hookState = useFingerspellingBuffer({
          result: INITIAL_IDLE_RESULT,
          isCameraActive: false,
          isClassifierReady: false,
        });
        return React.createElement('div', null, hookState.bufferText);
      }

      act(() => {
        root.render(React.createElement(Harness));
      });

      // Empty buffer: requestClear is a no-op
      act(() => {
        hookState.requestClear();
      });
      expect(hookState.isClearConfirmOpen).toBe(false);

      // Populate 'A', open clear confirm, then backspace to empty -> auto-closes
      act(() => {
        hookState.setBufferText('A');
      });
      act(() => {
        hookState.requestClear();
      });
      expect(hookState.isClearConfirmOpen).toBe(true);

      act(() => {
        hookState.handleBackspace();
      });
      expect(hookState.bufferText).toBe('');
      expect(hookState.isClearConfirmOpen).toBe(false);

      // Populate 'HI', open clear confirm, then setBufferText('') -> auto-closes
      act(() => {
        hookState.setBufferText('HI');
      });
      act(() => {
        hookState.requestClear();
      });
      expect(hookState.isClearConfirmOpen).toBe(true);

      act(() => {
        hookState.setBufferText('');
      });
      expect(hookState.bufferText).toBe('');
      expect(hookState.isClearConfirmOpen).toBe(false);

      act(() => {
        root.unmount();
      });
    });

    it('preserves bufferText intact across camera stop while resetting decoderSnapshot (P3, D-09)', () => {
      const container = createMinimalDomContainer();
      const root = createRoot(container);
      let hookState!: UseFingerspellingBufferReturn;

      function Harness(props: {
        result: ClassificationResult;
        isCameraActive: boolean;
        isClassifierReady: boolean;
      }) {
        hookState = useFingerspellingBuffer(props);
        return React.createElement('div', null, hookState.bufferText);
      }

      act(() => {
        root.render(
          React.createElement(Harness, {
            result: makeFrameResult('C'),
            isCameraActive: true,
            isClassifierReady: true,
          })
        );
      });

      act(() => {
        hookState.setBufferText('HI');
      });
      expect(hookState.bufferText).toBe('HI');

      // Stop camera: bufferText remains 'HI', decoderSnapshot resets to INITIAL_DECODER_SNAPSHOT
      act(() => {
        root.render(
          React.createElement(Harness, {
            result: INITIAL_IDLE_RESULT,
            isCameraActive: false,
            isClassifierReady: false,
          })
        );
      });
      expect(hookState.bufferText).toBe('HI');
      expect(hookState.decoderSnapshot).toEqual(INITIAL_DECODER_SNAPSHOT);

      act(() => {
        root.unmount();
      });
    });
  });
});
