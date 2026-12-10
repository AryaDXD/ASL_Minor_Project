import { describe, it, expect, vi } from 'vitest';
import { renderToString } from 'react-dom/server';
import { ModeSwitcher } from '../components/ModeSwitcher';
import { PushToSignButton } from '../components/PushToSignButton';
import { VocabularyCard } from '../components/VocabularyCard';
import { SensitivitySlider } from '../components/SensitivitySlider';
import { App } from '../App';
import type { VocabClassificationResult } from '../types/inference';

describe('Phase 4 Vocabulary UI Components (04-UI-SPEC.md)', () => {
  describe('ModeSwitcher (D-03)', () => {
    it('renders Fingerspelling active by default and Vocabulary pill with aria-pressed and group role', () => {
      const onModeChange = vi.fn();
      const html = renderToString(
        <ModeSwitcher mode="fingerspelling" onModeChange={onModeChange} />
      );

      expect(html).toContain('Recognition Mode');
      expect(html).toContain('Fingerspelling');
      expect(html).toContain('Vocabulary');
      expect(html).toContain('role="group"');
      expect(html).toContain('aria-pressed="true"');
      expect(html).toContain('aria-pressed="false"');
      expect(html).toContain('Switch to Fingerspelling Mode');
      expect(html).toContain('Switch to Vocabulary Mode');
    });

    it('marks Vocabulary active when mode is vocabulary', () => {
      const html = renderToString(
        <ModeSwitcher mode="vocabulary" onModeChange={vi.fn()} />
      );

      expect(html).toContain('data-testid="mode-tab-vocabulary"');
      expect(html).toContain('bg-indigo-600 text-white');
    });
  });

  describe('PushToSignButton (D-05)', () => {
    it('renders idle state copy, min-h-12, h-2 progress bar, and tabular-nums frame counter', () => {
      const html = renderToString(
        <PushToSignButton
          status="idle"
          frameCount={0}
          disabled={false}
          onStartRecording={vi.fn()}
          onStopAndClassify={vi.fn()}
          onCancelRecording={vi.fn()}
        />
      );

      expect(html).toContain('Hold to Sign (Space)');
      expect(html).toContain('min-h-12');
      expect(html).toContain('h-2');
      expect(html).toContain('tabular-nums');
      expect(html).toContain('0 / 120 frames');
      expect(html).toContain('0.0s');
    });

    it('renders recording, evaluating, and disabled states with UI-SPEC copy', () => {
      const recordingHtml = renderToString(
        <PushToSignButton
          status="recording"
          frameCount={30}
          disabled={false}
          onStartRecording={vi.fn()}
          onStopAndClassify={vi.fn()}
          onCancelRecording={vi.fn()}
        />
      );
      expect(recordingHtml).toContain('Recording Sign… Release to Classify');
      expect(recordingHtml).toContain('aria-pressed="true"');
      expect(recordingHtml).toContain('bg-rose-600');
      expect(recordingHtml).toContain('30 / 120 frames');
      expect(recordingHtml).toContain('1.0s');

      const evaluatingHtml = renderToString(
        <PushToSignButton
          status="evaluating"
          frameCount={0}
          disabled={false}
          onStartRecording={vi.fn()}
          onStopAndClassify={vi.fn()}
          onCancelRecording={vi.fn()}
        />
      );
      expect(evaluatingHtml).toContain('Classifying Clip…');

      const disabledHtml = renderToString(
        <PushToSignButton
          status="idle"
          frameCount={0}
          disabled={true}
          onStartRecording={vi.fn()}
          onStopAndClassify={vi.fn()}
          onCancelRecording={vi.fn()}
        />
      );
      expect(disabledHtml).toContain('Start Camera to Sign');
    });
  });

  describe('VocabularyCard (D-06, D-07, SGN-03)', () => {
    it('renders Standby, Loading, Error, and Ready states with 3 Top-3 placeholders', () => {
      const standbyHtml = renderToString(
        <VocabularyCard
          result={null}
          isCameraActive={false}
          isVocabReady={false}
          error={null}
          recentGlosses={[]}
          onClearGlosses={vi.fn()}
        />
      );
      expect(standbyHtml).toContain('Camera Standby');
      expect(standbyHtml).toContain(
        'Start camera feed to record isolated ASL vocabulary signs. Fingerspelling buffer is preserved.'
      );
      expect(standbyHtml).toContain('No recognized glosses yet');
      expect(standbyHtml).toContain('data-testid="runner-up-placeholder-2"');

      const loadingHtml = renderToString(
        <VocabularyCard
          result={null}
          isCameraActive={true}
          isVocabReady={false}
          error={null}
          recentGlosses={[]}
          onClearGlosses={vi.fn()}
        />
      );
      expect(loadingHtml).toContain('Loading Vocabulary Engine…');

      const errorHtml = renderToString(
        <VocabularyCard
          result={null}
          isCameraActive={true}
          isVocabReady={false}
          error="ONNX load error"
          recentGlosses={[]}
          onClearGlosses={vi.fn()}
        />
      );
      expect(errorHtml).toContain('Vocabulary Engine Offline');

      const readyHtml = renderToString(
        <VocabularyCard
          result={null}
          isCameraActive={true}
          isVocabReady={true}
          error={null}
          recentGlosses={[]}
          onClearGlosses={vi.fn()}
        />
      );
      expect(readyHtml).toContain('Ready for Isolated Sign');
    });

    it('renders accepted gloss, emerald confidence bar, LatencyBadge, Top-3 runner-ups, and recent gloss chips', () => {
      const accepted: VocabClassificationResult = {
        predictedGloss: 'book',
        confidence: 0.86,
        normalizedEntropy: 0.14,
        runnerUps: [
          { label: 'book', probability: 0.86 },
          { label: 'read', probability: 0.08 },
          { label: 'paper', probability: 0.03 },
        ],
        isUnknown: false,
        rejectionReason: null,
        humanReason: null,
        latencyMs: 5.4,
      };

      const html = renderToString(
        <VocabularyCard
          result={accepted}
          isCameraActive={true}
          isVocabReady={true}
          error={null}
          recentGlosses={['hello', 'book']}
          onClearGlosses={vi.fn()}
        />
      );

      expect(html).toContain('WLASL100 Vocabulary');
      expect(html).toContain('book');
      expect(html).toContain('86% Confidence');
      expect(html).toContain('bg-emerald-500');
      expect(html).toContain('Inference: 5.4ms');
      expect(html).toContain('CPU WASM');
      expect(html).toContain('read');
      expect(html).toContain('paper');
      expect(html).toContain('hello');
      expect(html).toContain('Clear Glosses');
    });

    it('renders Unknown / Other amber badge and human-readable reason on rejected clip', () => {
      const unknownResult: VocabClassificationResult = {
        predictedGloss: null,
        confidence: 0.32,
        normalizedEntropy: 0.78,
        runnerUps: [
          { label: 'drink', probability: 0.32 },
          { label: 'eat', probability: 0.25 },
          { label: 'water', probability: 0.18 },
        ],
        isUnknown: true,
        rejectionReason: 'low_confidence',
        humanReason:
          'Confidence below threshold — sign clearly or lower Vocab Sensitivity.',
        latencyMs: 4.1,
      };

      const html = renderToString(
        <VocabularyCard
          result={unknownResult}
          isCameraActive={true}
          isVocabReady={true}
          error={null}
          recentGlosses={[]}
          onClearGlosses={vi.fn()}
        />
      );

      expect(html).toContain('Unknown / Other');
      expect(html).toContain('bg-amber-500');
      expect(html).toContain(
        'Confidence below threshold — sign clearly or lower Vocab Sensitivity.'
      );
    });
  });

  describe('Parameterized SensitivitySlider (D-06)', () => {
    it('preserves Fingerspelling defaults and supports Vocabulary props', () => {
      const defaultHtml = renderToString(
        <SensitivitySlider value={0.7} onChange={vi.fn()} />
      );
      expect(defaultHtml).toContain('Sensitivity:');
      expect(defaultHtml).toContain('min="0.5"');
      expect(defaultHtml).toContain('max="0.9"');
      expect(defaultHtml).toContain('70%');

      const vocabHtml = renderToString(
        <SensitivitySlider
          id="vocab-sensitivity-slider"
          label="Vocab Sensitivity:"
          min={0.35}
          max={0.85}
          defaultValue={0.55}
          value={0.55}
          onChange={vi.fn()}
        />
      );
      expect(vocabHtml).toContain('Vocab Sensitivity:');
      expect(vocabHtml).toContain('id="vocab-sensitivity-slider"');
      expect(vocabHtml).toContain('min="0.35"');
      expect(vocabHtml).toContain('max="0.85"');
      expect(vocabHtml).toContain('55%');
    });
  });

  describe('App ModeSwitcher Integration (D-03, D-04)', () => {
    it('renders ModeSwitcher defaulting to Fingerspelling with FingerspellingBuffer visible', () => {
      const html = renderToString(<App />);

      expect(html).toContain('data-testid="mode-switcher"');
      expect(html).toContain('data-testid="mode-tab-fingerspelling"');
      expect(html).toContain('data-testid="mode-tab-vocabulary"');
      expect(html).toContain('data-testid="live-alphabet-card"');
      expect(html).toContain('data-testid="fingerspelling-buffer-card"');
      expect(html).not.toContain('data-testid="vocabulary-card"');
    });
  });
});
