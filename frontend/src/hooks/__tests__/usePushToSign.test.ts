import { describe, it, expect, vi, afterEach } from 'vitest';
import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import {
  usePushToSign,
  type UsePushToSignOptions,
  type UsePushToSignReturn,
} from '../usePushToSign';
import { AlphabetClassifierController } from '../useAlphabetClassifier';
import {
  useFingerspellingBuffer,
  type UseFingerspellingBufferReturn,
} from '../useFingerspellingBuffer';
import { INITIAL_IDLE_RESULT } from '../useAlphabetClassifier';
import {
  MAX_CLIP_FRAMES,
  MIN_CLIP_FRAMES,
  WLASL_SEQUENCE_LENGTH,
  type VocabClassificationResult,
  type WorkerInMessage,
  type WorkerOutMessage,
} from '../../types/inference';

function makeHandFrame(present = true): Float32Array {
  const frame = new Float32Array(128);
  if (present) {
    frame[127] = 1.0;
    frame[64] = 0.25;
  }
  return frame;
}

function makeAnchors(): Float32Array {
  return new Float32Array([0, 0, 0, 0, 0.5, 0.5, 0.0, 0.2]);
}

function createTestEnvironment() {
  const windowListeners = new Map<string, Set<(e: any) => void>>();

  const makeNode = (nodeType: number, tagName?: string): any => ({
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
  });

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

  const mockWindow = {
    addEventListener: vi.fn((type: string, cb: (e: any) => void) => {
      if (!windowListeners.has(type)) {
        windowListeners.set(type, new Set());
      }
      windowListeners.get(type)!.add(cb);
    }),
    removeEventListener: vi.fn((type: string, cb: (e: any) => void) => {
      windowListeners.get(type)?.delete(cb);
    }),
    dispatchWindowEvent: (type: string, event: any = {}) => {
      for (const cb of windowListeners.get(type) ?? []) {
        cb(event);
      }
    },
    HTMLIFrameElement: function HTMLIFrameElement() {},
    HTMLElement: function HTMLElement() {},
  };

  const container = mockDocument.createElement('div');
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  vi.stubGlobal('document', mockDocument);
  vi.stubGlobal('window', mockWindow);

  return { container: container as HTMLElement, mockDocument, mockWindow };
}

describe('usePushToSign, shared worker vocab dispatch, and keyboard isolation', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  describe('usePushToSign hook (D-04, D-05, D-06, SGN-02, SGN-03)', () => {
    it('records frames on Spacebar hold (ignoring repeat, modifiers, and focus-guarded elements) and dispatches prepared trajectory on release', () => {
      const { container, mockDocument, mockWindow } = createTestEnvironment();
      const root = createRoot(container);
      const classifyClip = vi.fn().mockReturnValue(true);

      let hookState!: UsePushToSignReturn;
      function Harness(props: UsePushToSignOptions) {
        hookState = usePushToSign(props);
        return React.createElement('div', null, hookState.status);
      }

      const baseFrame = makeHandFrame(true);
      const baseAnchors = makeAnchors();

      act(() => {
        root.render(
          React.createElement(Harness, {
            enabled: true,
            normalizedTensor: baseFrame,
            handAnchors: baseAnchors,
            confidenceThreshold: 0.55,
            classifyClip,
          })
        );
      });

      expect(hookState.status).toBe('idle');
      expect(hookState.frameCount).toBe(0);

      // Focus-guarded element: INPUT -> ignored
      mockDocument.activeElement = { tagName: 'INPUT', isContentEditable: false };
      act(() => {
        mockWindow.dispatchWindowEvent('keydown', {
          key: ' ',
          code: 'Space',
          preventDefault: vi.fn(),
        });
      });
      expect(hookState.status).toBe('idle');

      // Focus-guarded element: contentEditable -> ignored
      mockDocument.activeElement = { tagName: 'DIV', isContentEditable: true };
      act(() => {
        mockWindow.dispatchWindowEvent('keydown', {
          key: ' ',
          code: 'Space',
          preventDefault: vi.fn(),
        });
      });
      expect(hookState.status).toBe('idle');

      // Modifier key -> ignored
      mockDocument.activeElement = null;
      act(() => {
        mockWindow.dispatchWindowEvent('keydown', {
          key: ' ',
          code: 'Space',
          ctrlKey: true,
          preventDefault: vi.fn(),
        });
      });
      expect(hookState.status).toBe('idle');

      // Valid Spacebar hold -> starts recording
      const preventDefault = vi.fn();
      act(() => {
        mockWindow.dispatchWindowEvent('keydown', {
          key: ' ',
          code: 'Space',
          repeat: false,
          preventDefault,
        });
      });
      expect(preventDefault).toHaveBeenCalled();
      expect(hookState.status).toBe('recording');

      // Repeat Spacebar event -> ignored (does not reset or double-start)
      act(() => {
        mockWindow.dispatchWindowEvent('keydown', {
          key: ' ',
          code: 'Space',
          repeat: true,
          preventDefault: vi.fn(),
        });
      });
      expect(hookState.status).toBe('recording');

      // Feed 8 frames while recording
      for (let i = 0; i < 8; i++) {
        const frame = makeHandFrame(true);
        frame[64] = i * 0.01;
        const anchors = makeAnchors();
        anchors[4] = 0.4 + i * 0.01;
        act(() => {
          root.render(
            React.createElement(Harness, {
              enabled: true,
              normalizedTensor: frame,
              handAnchors: anchors,
              confidenceThreshold: 0.55,
              classifyClip,
            })
          );
        });
      }

      expect(hookState.frameCount).toBeGreaterThanOrEqual(MIN_CLIP_FRAMES);

      // Release Spacebar -> prepares (32 * 140 = 4480) trajectory and invokes classifyClip
      act(() => {
        mockWindow.dispatchWindowEvent('keyup', {
          key: ' ',
          code: 'Space',
          preventDefault: vi.fn(),
        });
      });

      expect(classifyClip).toHaveBeenCalledTimes(1);
      const callArg = classifyClip.mock.calls[0][0];
      expect(callArg.trajectory).toBeInstanceOf(Float32Array);
      expect(callArg.trajectory.length).toBe(WLASL_SEQUENCE_LENGTH * 140);
      expect(callArg.recordedFrames).toBeGreaterThanOrEqual(MIN_CLIP_FRAMES);
      expect(callArg.validHandFrames).toBeGreaterThanOrEqual(MIN_CLIP_FRAMES);
      expect(callArg.confidenceThreshold).toBe(0.55);
      expect(hookState.status).toBe('evaluating');

      act(() => {
        root.unmount();
      });
    });

    it('produces local Unknown / Other result without invoking worker when clip < MIN_CLIP_FRAMES or lacks valid hands', () => {
      const { container } = createTestEnvironment();
      const root = createRoot(container);
      const classifyClip = vi.fn().mockReturnValue(true);

      let hookState!: UsePushToSignReturn;
      function Harness(props: UsePushToSignOptions) {
        hookState = usePushToSign(props);
        return React.createElement('div', null, hookState.status);
      }

      // Case 1: Too few frames (< 6)
      act(() => {
        root.render(
          React.createElement(Harness, {
            enabled: true,
            normalizedTensor: makeHandFrame(true),
            handAnchors: makeAnchors(),
            confidenceThreshold: 0.55,
            classifyClip,
          })
        );
      });

      act(() => {
        hookState.startRecording();
      });
      expect(hookState.status).toBe('recording');

      // Only 2 additional frames -> total < 6
      for (let i = 0; i < 2; i++) {
        act(() => {
          root.render(
            React.createElement(Harness, {
              enabled: true,
              normalizedTensor: makeHandFrame(true),
              handAnchors: makeAnchors(),
              confidenceThreshold: 0.55,
              classifyClip,
            })
          );
        });
      }

      act(() => {
        hookState.stopAndClassify();
      });

      expect(classifyClip).not.toHaveBeenCalled();
      expect(hookState.status).toBe('idle');
      expect(hookState.localResult?.isUnknown).toBe(true);
      expect(hookState.localResult?.rejectionReason).toBe('clip_too_short');

      // Case 2: >= 6 frames but all zero-presence (no valid hands)
      act(() => {
        hookState.resetLocalResult();
        hookState.startRecording();
      });

      for (let i = 0; i < 7; i++) {
        act(() => {
          root.render(
            React.createElement(Harness, {
              enabled: true,
              normalizedTensor: makeHandFrame(false),
              handAnchors: makeAnchors(),
              confidenceThreshold: 0.55,
              classifyClip,
            })
          );
        });
      }

      act(() => {
        hookState.stopAndClassify();
      });

      expect(classifyClip).not.toHaveBeenCalled();
      expect(hookState.status).toBe('idle');
      expect(hookState.localResult?.isUnknown).toBe(true);
      expect(hookState.localResult?.rejectionReason).toBe('insufficient_hands');

      act(() => {
        root.unmount();
      });
    });

    it('auto-stops and classifies at MAX_CLIP_FRAMES=120, and cancels cleanly on window.blur or enabled=false', () => {
      const { container, mockWindow } = createTestEnvironment();
      const root = createRoot(container);
      const classifyClip = vi.fn().mockReturnValue(true);

      let hookState!: UsePushToSignReturn;
      function Harness(props: UsePushToSignOptions) {
        hookState = usePushToSign(props);
        return React.createElement('div', null, hookState.status);
      }

      act(() => {
        root.render(
          React.createElement(Harness, {
            enabled: true,
            normalizedTensor: makeHandFrame(true),
            handAnchors: makeAnchors(),
            confidenceThreshold: 0.55,
            classifyClip,
          })
        );
      });

      // Test window.blur cancellation
      act(() => {
        hookState.startRecording();
      });
      expect(hookState.status).toBe('recording');
      act(() => {
        mockWindow.dispatchWindowEvent('blur');
      });
      expect(hookState.status).toBe('idle');
      expect(hookState.frameCount).toBe(0);
      expect(classifyClip).not.toHaveBeenCalled();

      // Test enabled=false cancellation (mode switch or camera stop)
      act(() => {
        hookState.startRecording();
      });
      expect(hookState.status).toBe('recording');
      act(() => {
        root.render(
          React.createElement(Harness, {
            enabled: false,
            normalizedTensor: makeHandFrame(true),
            handAnchors: makeAnchors(),
            confidenceThreshold: 0.55,
            classifyClip,
          })
        );
      });
      expect(hookState.status).toBe('idle');
      expect(hookState.frameCount).toBe(0);
      expect(classifyClip).not.toHaveBeenCalled();

      // Re-enable and feed MAX_CLIP_FRAMES=120 frames -> auto-stops & classifies
      act(() => {
        root.render(
          React.createElement(Harness, {
            enabled: true,
            normalizedTensor: makeHandFrame(true),
            handAnchors: makeAnchors(),
            confidenceThreshold: 0.55,
            classifyClip,
          })
        );
      });
      act(() => {
        hookState.startRecording();
      });

      for (let i = 0; i < MAX_CLIP_FRAMES; i++) {
        act(() => {
          root.render(
            React.createElement(Harness, {
              enabled: true,
              normalizedTensor: makeHandFrame(true),
              handAnchors: makeAnchors(),
              confidenceThreshold: 0.55,
              classifyClip,
            })
          );
        });
      }

      expect(classifyClip).toHaveBeenCalledTimes(1);
      expect(classifyClip.mock.calls[0][0].recordedFrames).toBe(MAX_CLIP_FRAMES);
      expect(hookState.status).toBe('evaluating');

      act(() => {
        root.unmount();
      });
    });
  });

  describe('Shared worker vocabulary dispatch in AlphabetClassifierController', () => {
    it('dispatches INIT_VOCAB and CLASSIFY_CLIP and handles VOCAB_READY / VOCAB_RESULT', () => {
      const postMessage = vi.fn();
      const terminate = vi.fn();
      const mockWorker = {
        postMessage,
        terminate,
        onmessage: null,
        onerror: null,
      } as unknown as Worker;

      const onStateChange = vi.fn();
      const controller = new AlphabetClassifierController(
        { enabled: true },
        () => mockWorker,
        onStateChange
      );

      controller.handleWorkerMessage({ type: 'READY' } satisfies WorkerOutMessage);
      controller.initVocab('/models/wlasl100_classifier.onnx', '/models/wlasl100_classes.json');

      expect(postMessage).toHaveBeenCalledWith({
        type: 'INIT_VOCAB',
        vocabModelUrl: '/models/wlasl100_classifier.onnx',
        vocabClassesUrl: '/models/wlasl100_classes.json',
      } satisfies WorkerInMessage);

      controller.handleWorkerMessage({ type: 'VOCAB_READY' } satisfies WorkerOutMessage);
      expect(controller.getVocabReady()).toBe(true);

      const trajectory = new Float32Array(WLASL_SEQUENCE_LENGTH * 140);
      const dispatched = controller.classifyClip({
        trajectory,
        recordedFrames: 24,
        validHandFrames: 24,
        confidenceThreshold: 0.55,
      });
      expect(dispatched).toBe(true);
      expect(postMessage).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'CLASSIFY_CLIP',
          recordedFrames: 24,
          validHandFrames: 24,
          confidenceThreshold: 0.55,
        })
      );

      const mockVocabResult: VocabClassificationResult = {
        predictedGloss: 'book',
        confidence: 0.88,
        normalizedEntropy: 0.14,
        runnerUps: [
          { label: 'book', probability: 0.88 },
          { label: 'read', probability: 0.06 },
          { label: 'paper', probability: 0.03 },
        ],
        isUnknown: false,
        rejectionReason: null,
        humanReason: null,
        latencyMs: 6.2,
      };

      controller.handleWorkerMessage({
        type: 'VOCAB_RESULT',
        result: mockVocabResult,
      } satisfies WorkerOutMessage);

      expect(controller.getVocabResult()).toEqual(mockVocabResult);
      controller.clearVocabResult();
      expect(controller.getVocabResult()).toBeNull();
    });
  });

  describe('Fingerspelling keyboard isolation (D-03, D-04)', () => {
    it('ignores Spacebar and buffer shortcuts when isKeyboardEnabled=false while preserving bufferText', () => {
      const { container, mockWindow } = createTestEnvironment();
      const root = createRoot(container);

      let bufferState!: UseFingerspellingBufferReturn;
      function BufferHarness(props: { isKeyboardEnabled: boolean }) {
        bufferState = useFingerspellingBuffer({
          result: INITIAL_IDLE_RESULT,
          isCameraActive: false,
          isClassifierReady: false,
          isKeyboardEnabled: props.isKeyboardEnabled,
        });
        return React.createElement('div', null, bufferState.bufferText);
      }

      act(() => {
        root.render(React.createElement(BufferHarness, { isKeyboardEnabled: true }));
      });
      act(() => {
        bufferState.setBufferText('HELLO');
      });
      expect(bufferState.bufferText).toBe('HELLO');

      // Switch to Vocabulary mode (isKeyboardEnabled=false)
      act(() => {
        root.render(React.createElement(BufferHarness, { isKeyboardEnabled: false }));
      });

      // Spacebar should NOT insert space into bufferText
      act(() => {
        mockWindow.dispatchWindowEvent('keydown', {
          key: ' ',
          code: 'Space',
          preventDefault: vi.fn(),
        });
      });
      expect(bufferState.bufferText).toBe('HELLO');

      // Switch back to Fingerspelling mode -> bufferText still intact and Spacebar works again
      act(() => {
        root.render(React.createElement(BufferHarness, { isKeyboardEnabled: true }));
      });
      act(() => {
        mockWindow.dispatchWindowEvent('keydown', {
          key: ' ',
          code: 'Space',
          preventDefault: vi.fn(),
        });
      });
      expect(bufferState.bufferText).toBe('HELLO ');

      act(() => {
        root.unmount();
      });
    });

    it('exits evaluating on vocabError, blocks Spacebar while evaluating, and catches non-finite clip errors', () => {
      const { container, mockWindow } = createTestEnvironment();
      const root = createRoot(container);
      const classifyClip = vi.fn().mockReturnValue(true);

      let hookState!: UsePushToSignReturn;
      function Harness(props: UsePushToSignOptions) {
        hookState = usePushToSign(props);
        return React.createElement('div', null, hookState.status);
      }

      const baseFrame = makeHandFrame(true);
      const baseProps: UsePushToSignOptions = {
        enabled: true,
        normalizedTensor: baseFrame,
        confidenceThreshold: 0.55,
        classifyClip,
        vocabResult: null,
        vocabError: null,
      };

      act(() => {
        root.render(React.createElement(Harness, baseProps));
      });
      act(() => {
        hookState.startRecording();
      });
      for (let i = 0; i < 6; i++) {
        act(() => {
          const f = new Float32Array(baseFrame);
          f[0] = i * 0.01;
          root.render(React.createElement(Harness, { ...baseProps, normalizedTensor: f }));
        });
      }
      act(() => {
        hookState.stopAndClassify();
      });
      expect(hookState.status).toBe('evaluating');

      // Spacebar while evaluating must not start a new recording
      act(() => {
        mockWindow.dispatchWindowEvent('keydown', {
          key: ' ',
          code: 'Space',
          preventDefault: vi.fn(),
        });
      });
      expect(hookState.status).toBe('evaluating');

      // Worker error transitions evaluating -> idle
      act(() => {
        root.render(React.createElement(Harness, { ...baseProps, vocabError: 'Worker failed' }));
      });
      expect(hookState.status).toBe('idle');

      // Non-finite frame during recording is caught cleanly without crashing
      act(() => {
        hookState.startRecording();
      });
      for (let i = 0; i < 6; i++) {
        act(() => {
          const f = new Float32Array(baseFrame);
          f[0] = i === 2 ? Number.NaN : i * 0.01;
          root.render(React.createElement(Harness, { ...baseProps, normalizedTensor: f }));
        });
      }
      act(() => {
        hookState.stopAndClassify();
      });
      expect(hookState.status).toBe('idle');
      expect(hookState.localResult?.rejectionReason).toBe('insufficient_hands');

      act(() => {
        root.unmount();
      });
    });
  });
});
