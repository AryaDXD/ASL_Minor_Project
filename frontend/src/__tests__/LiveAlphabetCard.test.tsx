import { describe, it, expect } from 'vitest';
import { renderToString } from 'react-dom/server';
import { LiveAlphabetCard } from '../components/LiveAlphabetCard';
import type { ClassificationResult } from '../types/inference';

describe('LiveAlphabetCard Component', () => {
  it('renders confident predicted letter glyph (text-5xl font-semibold) and emerald theme badge for confidence >= 0.85', () => {
    const result: ClassificationResult = {
      predictedLabel: 'A',
      confidence: 0.92,
      runnerUps: [
        { label: 'S', probability: 0.05 },
        { label: 'E', probability: 0.02 },
        { label: 'M', probability: 0.01 },
      ],
      isIdle: false,
      latencyMs: 3.2,
    };

    const html = renderToString(
      <LiveAlphabetCard
        result={result}
        isReady={true}
        error={null}
        dwellProgress={0.5}
        fps={28}
      />
    );

    expect(html).toContain('data-testid="live-alphabet-card"');
    expect(html).toContain('data-testid="predicted-letter-glyph"');
    expect(html).toContain('text-5xl font-semibold');
    expect(html).toContain('>A<');
    expect(html).toContain('92% Confidence');
    expect(html).toContain('bg-emerald-500');
    expect(html).toContain('text-emerald-400');
    expect(html).toContain('border-emerald-800');
    expect(html).toContain('Inference: 3.2ms • 28 FPS • CPU WASM');
    expect(html).toContain('bg-indigo-600');
    expect(html).toContain('aria-valuenow="50"');
    // Top-3 runner-ups
    expect(html).toContain('data-testid="runner-ups-container"');
    expect(html).toContain('>S<');
    expect(html).toContain('5%');
    expect(html).toContain('>E<');
    expect(html).toContain('2%');
    expect(html).toContain('>M<');
    expect(html).toContain('1%');
  });

  it('renders cyan theme (border-cyan-700) for moderate confidence (0.70 - 0.84)', () => {
    const result: ClassificationResult = {
      predictedLabel: 'B',
      confidence: 0.78,
      runnerUps: [
        { label: 'D', probability: 0.12 },
        { label: 'F', probability: 0.06 },
        { label: 'K', probability: 0.04 },
      ],
      isIdle: false,
      latencyMs: 2.8,
    };

    const html = renderToString(
      <LiveAlphabetCard result={result} isReady={true} error={null} />
    );

    expect(html).toContain('>B<');
    expect(html).toContain('78% Confidence');
    expect(html).toContain('bg-cyan-500');
    expect(html).toContain('text-cyan-400');
    expect(html).toContain('border-cyan-700');
  });

  it('renders amber theme (border-amber-700) for sub-threshold confidence (< 0.70) with predicted label', () => {
    const result: ClassificationResult = {
      predictedLabel: 'C',
      confidence: 0.65,
      runnerUps: [
        { label: 'O', probability: 0.20 },
        { label: 'E', probability: 0.10 },
        { label: 'D', probability: 0.05 },
      ],
      isIdle: false,
      latencyMs: 3.1,
    };

    const html = renderToString(
      <LiveAlphabetCard result={result} isReady={true} error={null} />
    );

    expect(html).toContain('>C<');
    expect(html).toContain('65% Confidence');
    expect(html).toContain('bg-amber-500');
    expect(html).toContain('text-amber-400');
    expect(html).toContain('border-amber-700');
  });

  it('renders Uncertain Handshape when sub-threshold non-nothing result has runnerUps[0].probability === confidence', () => {
    const result: ClassificationResult = {
      predictedLabel: null,
      confidence: 0.55,
      runnerUps: [
        { label: 'A', probability: 0.55 },
        { label: 'S', probability: 0.25 },
        { label: 'T', probability: 0.15 },
      ],
      isIdle: true,
      latencyMs: 3.0,
    };

    const html = renderToString(
      <LiveAlphabetCard result={result} isReady={true} error={null} />
    );

    expect(html).toContain('data-testid="recognition-uncertain"');
    expect(html).toContain('Uncertain Handshape');
    expect(html).toContain(
      'Handshape confidence is below the sensitivity threshold. Hold hand steady or adjust webcam lighting.'
    );
    // Runner-ups still rendered for disambiguation per UI-SPEC
    expect(html).toContain('>A<');
    expect(html).toContain('55%');
  });

  it('renders Resting / Transition when worker emits nothing idle output (runnerUps[0].probability < confidence)', () => {
    const result: ClassificationResult = {
      predictedLabel: null,
      confidence: 0.94,
      runnerUps: [
        { label: 'A', probability: 0.03 },
        { label: 'B', probability: 0.02 },
        { label: 'C', probability: 0.01 },
      ],
      isIdle: true,
      latencyMs: 2.9,
    };

    const html = renderToString(
      <LiveAlphabetCard result={result} isReady={true} error={null} />
    );

    expect(html).toContain('data-testid="recognition-resting"');
    expect(html).toContain('Resting / Transition');
    expect(html).toContain(
      'Hand relaxed or moving between letters. Hold a target letter pose or trace J / Z.'
    );
    expect(html).not.toContain('Uncertain Handshape');
  });

  it('renders No Hand Detected with permanently mounted h-2 confidence and dwell progressbar tracks in Idle state', () => {
    const result: ClassificationResult = {
      predictedLabel: null,
      confidence: 0,
      runnerUps: [],
      isIdle: true,
      latencyMs: 0,
    };

    const html = renderToString(
      <LiveAlphabetCard result={result} isReady={true} error={null} />
    );

    expect(html).toContain('data-testid="recognition-idle"');
    expect(html).toContain('No Hand Detected');
    expect(html).toContain(
      'Position hand within the webcam frame to initiate real-time ASL fingerspelling recognition.'
    );
    // Permanently mounted h-2 dual bars
    expect(html).toContain('data-testid="confidence-bar-container"');
    expect(html).toContain('data-testid="dwell-bar-container"');
    expect(html).toContain('role="progressbar"');
    expect(html).toContain('h-2');
    // 3 em-dashes for empty runner-ups
    expect(html).toContain('data-testid="runner-up-placeholder-0"');
    expect(html).toContain('data-testid="runner-up-placeholder-1"');
    expect(html).toContain('data-testid="runner-up-placeholder-2"');
  });

  it('renders loading placeholder with permanently mounted h-2 progressbar tracks while WASM initializes', () => {
    const result: ClassificationResult = {
      predictedLabel: null,
      confidence: 0,
      runnerUps: [],
      isIdle: true,
      latencyMs: 0,
    };

    const html = renderToString(
      <LiveAlphabetCard result={result} isReady={false} error={null} />
    );

    expect(html).toContain('data-testid="recognition-loading"');
    expect(html).toContain('Initializing WASM Engine...');
    expect(html).toContain('data-testid="confidence-bar-container"');
    expect(html).toContain('data-testid="dwell-bar-container"');
  });

  it('renders Inference Engine Offline banner when inference error is reported and camera is active', () => {
    const result: ClassificationResult = {
      predictedLabel: null,
      confidence: 0,
      runnerUps: [],
      isIdle: true,
      latencyMs: 0,
    };

    const html = renderToString(
      <LiveAlphabetCard
        result={result}
        isReady={true}
        error="WASM session creation failed"
        isCameraActive={true}
      />
    );

    expect(html).toContain('data-testid="recognition-error"');
    expect(html).toContain(
      'Inference Engine Offline: WASM worker failed to evaluate neural network. Reload page or verify WebAssembly SIMD support in your browser.'
    );
  });

  it('checks Camera Standby before stale error, confidence, runnerUps, latencyMs, and dwellProgress (D-09, D-10)', () => {
    const staleResult: ClassificationResult = {
      predictedLabel: 'A',
      confidence: 0.96,
      runnerUps: [{ label: 'S', probability: 0.04 }],
      isIdle: false,
      latencyMs: 4.7,
    };

    const html = renderToString(
      <LiveAlphabetCard
        result={staleResult}
        isReady={true}
        error="Stale WASM error"
        isCameraActive={false}
        dwellProgress={0.85}
        fps={29}
      />
    );

    expect(html).toContain('data-testid="recognition-standby"');
    expect(html).toContain('Camera Standby');
    expect(html).not.toContain('data-testid="recognition-error"');
    expect(html).not.toContain('Inference Engine Offline');
    expect(html).not.toContain('96% Confidence');
    expect(html).toContain('Inference: 0.0ms • 0 FPS • CPU WASM');
    expect(html).toContain('data-testid="confidence-bar-container"');
    expect(html).toContain('data-testid="dwell-bar-container"');
    expect(html).toContain('data-testid="runner-up-placeholder-0"');
    expect(html).toContain('data-testid="runner-up-placeholder-1"');
    expect(html).toContain('data-testid="runner-up-placeholder-2"');
    expect(html).not.toContain('data-testid="runner-up-0"');
  });

  it('renders Dynamic Stroke • Instant Commit badge and emerald dwell snap for dynamic J/Z predictions', () => {
    const dynamicResult: ClassificationResult = {
      predictedLabel: 'J',
      confidence: 0.93,
      runnerUps: [{ label: 'Z', probability: 0.04 }],
      isIdle: false,
      latencyMs: 3.6,
      source: 'dynamic',
    };

    const html = renderToString(
      <LiveAlphabetCard
        result={dynamicResult}
        isReady={true}
        error={null}
        isCameraActive={true}
        fps={30}
      />
    );

    expect(html).toContain('data-testid="dynamic-stroke-badge"');
    expect(html).toContain('Dynamic Stroke • Instant Commit');
    expect(html).toContain('>J<');
    expect(html).toContain('data-testid="dwell-bar-fill"');
    expect(html).toContain('bg-emerald-500');
    expect(html).toContain('width:100%');
  });

  it('renders Repeat Guard label when isRepeatGuarded is true', () => {
    const result: ClassificationResult = {
      predictedLabel: 'L',
      confidence: 0.91,
      runnerUps: [{ label: 'D', probability: 0.05 }],
      isIdle: false,
      latencyMs: 2.7,
    };

    const html = renderToString(
      <LiveAlphabetCard
        result={result}
        isReady={true}
        error={null}
        isCameraActive={true}
        isRepeatGuarded={true}
      />
    );

    expect(html).toContain('data-testid="repeat-guard-label"');
    expect(html).toContain('Repeat Guard: Release or slide slightly to repeat');
  });

  it('clamps runner-ups to exactly 3 slots even with fewer or more candidates', () => {
    const partialResult: ClassificationResult = {
      predictedLabel: 'D',
      confidence: 0.90,
      runnerUps: [{ label: 'F', probability: 0.08 }],
      isIdle: false,
      latencyMs: 2.5,
    };

    const htmlPartial = renderToString(
      <LiveAlphabetCard result={partialResult} isReady={true} error={null} />
    );

    expect(htmlPartial).toContain('data-testid="runner-up-0"');
    expect(htmlPartial).toContain('data-testid="runner-up-placeholder-0"');
    expect(htmlPartial).toContain('data-testid="runner-up-placeholder-1"');
    expect(htmlPartial).not.toContain('data-testid="runner-up-placeholder-2"');

    const excessResult: ClassificationResult = {
      predictedLabel: 'D',
      confidence: 0.90,
      runnerUps: [
        { label: 'F', probability: 0.05 },
        { label: 'K', probability: 0.03 },
        { label: 'B', probability: 0.01 },
        { label: 'L', probability: 0.005 },
        { label: 'R', probability: 0.005 },
      ],
      isIdle: false,
      latencyMs: 2.5,
    };

    const htmlExcess = renderToString(
      <LiveAlphabetCard result={excessResult} isReady={true} error={null} />
    );

    expect(htmlExcess).toContain('data-testid="runner-up-0"');
    expect(htmlExcess).toContain('data-testid="runner-up-1"');
    expect(htmlExcess).toContain('data-testid="runner-up-2"');
    expect(htmlExcess).not.toContain('data-testid="runner-up-3"');
  });

  it('mitigates XSS (T-03-07) by escaping label strings in DOM output', () => {
    const maliciousResult: ClassificationResult = {
      predictedLabel: '<script>alert("xss")</script>',
      confidence: 0.95,
      runnerUps: [{ label: '<img src=x onerror=alert(1)>', probability: 0.05 }],
      isIdle: false,
      latencyMs: 2.0,
    };

    const html = renderToString(
      <LiveAlphabetCard result={maliciousResult} isReady={true} error={null} />
    );

    expect(html).not.toContain('<script>alert("xss")</script>');
    expect(html).toContain('&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;');
    expect(html).not.toContain('<img src=x onerror=alert(1)>');
    expect(html).toContain('&lt;img src=x onerror=alert(1)&gt;');
  });

  it('enforces 03-UI-SPEC.md 4-size/2-weight typography and 4px spacing scale with zero legacy overrides', () => {
    const result: ClassificationResult = {
      predictedLabel: 'A',
      confidence: 0.92,
      runnerUps: [{ label: 'S', probability: 0.05 }],
      isIdle: false,
      latencyMs: 3.2,
    };

    const html = renderToString(
      <LiveAlphabetCard result={result} isReady={true} error={null} />
    );

    const forbiddenTokens = [
      'font-bold',
      'font-black',
      'font-medium',
      'text-[11px]',
      'text-[10px]',
      'text-3xl',
      'text-6xl',
      'pb-3',
      'h-1.5',
      'px-2.5',
      'py-1.5',
      'py-0.5',
      'space-x-1.5',
      'space-y-1.5',
      'w-3 ',
    ];
    for (const token of forbiddenTokens) {
      expect(html).not.toContain(token);
    }
  });
});
