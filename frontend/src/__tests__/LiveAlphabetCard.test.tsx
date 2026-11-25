import { describe, it, expect } from 'vitest';
import { renderToString } from 'react-dom/server';
import { LiveAlphabetCard } from '../components/LiveAlphabetCard';
import type { ClassificationResult } from '../types/inference';

describe('LiveAlphabetCard Component', () => {
  it('renders confident predicted letter glyph and emerald theme badge for confidence >= 0.85', () => {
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
      <LiveAlphabetCard result={result} isReady={true} error={null} />
    );

    expect(html).toContain('data-testid="live-alphabet-card"');
    expect(html).toContain('data-testid="predicted-letter-glyph"');
    expect(html).toContain('>A<');
    expect(html).toContain('92% Confidence');
    expect(html).toContain('bg-emerald-500');
    expect(html).toContain('text-emerald-400');
    expect(html).toContain('border-emerald-800');
    // Top-3 runner-ups
    expect(html).toContain('data-testid="runner-ups-container"');
    expect(html).toContain('>S<');
    expect(html).toContain('5%');
    expect(html).toContain('>E<');
    expect(html).toContain('2%');
    expect(html).toContain('>M<');
    expect(html).toContain('1%');
  });

  it('renders cyan theme for moderate confidence (0.70 - 0.84)', () => {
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
    expect(html).toContain('border-cyan-800');
  });

  it('renders amber theme for sub-threshold confidence (< 0.70) with predicted label', () => {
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
    expect(html).toContain('border-amber-800');
  });

  it('renders UNCERTAIN heading and copy when sub-threshold and predictedLabel is null or UNCERTAIN', () => {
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
    expect(html).toContain('UNCERTAIN');
    expect(html).toContain('Handshape confidence below threshold');
    // Runner-ups still rendered for disambiguation per UI-SPEC
    expect(html).toContain('>A<');
    expect(html).toContain('55%');
  });

  it('renders IDLE heading and copy when hand is absent (zero-presence bypass)', () => {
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
    expect(html).toContain('IDLE');
    expect(html).toContain('Position hand in camera frame');
    // Should render 3 em-dashes for empty runner-ups
    expect(html).toContain('data-testid="runner-up-placeholder-0"');
    expect(html).toContain('data-testid="runner-up-placeholder-1"');
    expect(html).toContain('data-testid="runner-up-placeholder-2"');
  });

  it('renders loading placeholder while WASM engine initializes', () => {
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
  });

  it('renders error banner when inference error is reported', () => {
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
      />
    );

    expect(html).toContain('data-testid="recognition-error"');
    expect(html).toContain('Inference Error: WASM session creation failed');
  });

  it('clamps runner-ups to exactly 3 slots even with fewer or more candidates', () => {
    // 1 candidate provided -> 1 item + 2 placeholders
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

    // 5 candidates provided -> clamped to top 3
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

  it('mitigates XSS (T-02-07) by escaping label strings in DOM output', () => {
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
});
