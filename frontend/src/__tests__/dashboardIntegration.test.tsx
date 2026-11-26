import { describe, it, expect, vi, beforeEach } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { renderToString } from 'react-dom/server';
import { App } from '../App';

describe('Dashboard Integration: Alphabet Recognition & Layout Hierarchy', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('renders the complete split-view layout with camera section and recognition right column', () => {
    const html = renderToString(<App />);

    // Top header & subtitle copy (UI-SPEC copy hygiene)
    expect(html).toContain('ASL Interpreter');
    expect(html).toContain('Real-Time Fingerspelling &amp; Dynamic Letter Recognition');

    // Left column: Camera feed section (7 cols)
    expect(html).toContain('lg:col-span-7');
    expect(html).toContain('Webcam Feed &amp; Hand Landmarks');
    expect(html).toContain('Start Camera Feed');

    // Right column: Alphabet recognition, buffer, decoder controls, sensitivity & inspector (5 cols)
    expect(html).toContain('lg:col-span-5');
    expect(html).toContain('data-testid="live-alphabet-card"');
    expect(html).toContain('data-testid="fingerspelling-buffer-card"');
    expect(html).toContain('data-testid="decoder-controls"');
    expect(html).toContain('data-testid="sensitivity-slider-container"');
    expect(html).toContain('data-testid="normalization-inspector"');
  });

  it('positions right-column workflow panels in exact UI-SPEC DOM order', () => {
    const html = renderToString(<App />);

    const liveCardIndex = html.indexOf('data-testid="live-alphabet-card"');
    const bufferIndex = html.indexOf('data-testid="fingerspelling-buffer-card"');
    const decoderControlsIndex = html.indexOf('data-testid="decoder-controls"');
    const sliderIndex = html.indexOf('data-testid="sensitivity-slider-container"');
    const inspectorIndex = html.indexOf('data-testid="normalization-inspector"');

    expect(liveCardIndex).toBeGreaterThan(-1);
    expect(bufferIndex).toBeGreaterThan(-1);
    expect(decoderControlsIndex).toBeGreaterThan(-1);
    expect(sliderIndex).toBeGreaterThan(-1);
    expect(inspectorIndex).toBeGreaterThan(-1);

    // Exact order: LiveAlphabetCard -> FingerspellingBuffer -> DecoderControls -> SensitivitySlider -> NormalizationInspector
    expect(liveCardIndex).toBeLessThan(bufferIndex);
    expect(bufferIndex).toBeLessThan(decoderControlsIndex);
    expect(decoderControlsIndex).toBeLessThan(sliderIndex);
    expect(sliderIndex).toBeLessThan(inspectorIndex);
  });

  it('renders NormalizationInspector collapsed by default with valid bg-slate-800/60 header', () => {
    const html = renderToString(<App />);

    // Inspector toggle button should indicate collapsed state
    expect(html).toContain('aria-expanded="false"');
    expect(html).toContain('Live Normalization Inspector');
    expect(html).toContain('128 floats');
    expect(html).toContain('bg-slate-800/60');

    // When collapsed, detailed sub-panels are not rendered
    expect(html).not.toContain('data-testid="hand-presence-left"');
    expect(html).not.toContain('data-testid="palm-denominator"');
    expect(html).not.toContain('data-testid="origin-check"');
  });

  it('initializes SensitivitySlider with DEFAULT_SENSITIVITY_THRESHOLD (70%) and renders CPU WASM badge', () => {
    const html = renderToString(<App />);

    expect(html).toContain('Sensitivity:');
    expect(html).toContain('70%');
    expect(html).toContain('value="0.7"');
    expect(html).toContain('min="0.5"');
    expect(html).toContain('max="0.9"');
    expect(html).toContain('step="0.05"');
    expect(html).toContain('data-testid="latency-badge"');
    expect(html).toContain('CPU WASM');
  });

  it('renders clean Standby state without framing warnings and gates SkeletonOverlay on isStreaming (D-09, UI-SPEC E1)', () => {
    const html = renderToString(<App />);

    // Initial render is idle (isStreaming === false): Standby overlay + Start Camera Feed, no framing warning
    expect(html).toContain('data-testid="camera-standby-overlay"');
    expect(html).toContain('Start Camera Feed');
    expect(html).toContain('data-testid="recognition-standby"');
    expect(html).not.toContain('data-testid="alert-hand-boundary"');

    // Verify source gating of SkeletonOverlay & activeDetectionResult in App.tsx and ErrorBoundary in main.tsx
    const appSource = readFileSync(resolve(__dirname, '../App.tsx'), 'utf-8');
    expect(appSource).toContain('const isStreaming = cameraStatus === \'active\';');
    expect(appSource).toContain('const activeDetectionResult = isStreaming ? detectionResult : null;');
    expect(appSource).toContain('detectionResult={isStreaming ? detectionResult : null}');
    expect(appSource).toContain('visible={showSkeleton && isStreaming}');
    expect(appSource).toContain('extractHandAnchors');
    expect(appSource).toContain('useFingerspellingBuffer');
    expect(appSource).toContain('landmarkerError');

    const mainSource = readFileSync(resolve(__dirname, '../main.tsx'), 'utf-8');
    expect(mainSource).toContain('<ErrorBoundary>');
  });

  it('enforces 03-UI-SPEC typography, 4px spacing, indigo slot reservation, flex-wrap, and copy hygiene in App.tsx', () => {
    const html = renderToString(<App />);
    const appSource = readFileSync(resolve(__dirname, '../App.tsx'), 'utf-8');

    expect(html).toContain('flex-wrap');
    expect(appSource).toContain('bg-slate-800/60');

    // Disallowed classes from 02-UI-REVIEW.md carry-forward audit
    const forbiddenTokens = [
      'bg-slate-850',
      'font-bold',
      'font-medium',
      'text-lg',
      'text-[10px]',
      'text-[11px]',
      'h-9',
      'w-9',
      'px-2.5',
      'px-3',
      'px-5',
      'p-5',
      'p-3',
      'p-2.5',
      'gap-3',
      'py-3.5',
      'py-0.5',
      'space-x-1.5',
      'space-x-2.5',
      'space-x-3',
      'space-y-1.5',
      'w-3.5',
      'shadow-indigo-',
      'bg-indigo-900',
      'border-indigo-700',
      'text-indigo-400',
    ];

    for (const token of forbiddenTokens) {
      expect(appSource).not.toContain(token);
      expect(html).not.toContain(token);
    }

    // Legacy milestone/requirement tags must never appear in user-facing copy
    const forbiddenCopy = ['Phase 02:', 'Phase 03:', 'LND-02', 'BUF-03', 'ALP-02'];
    for (const tag of forbiddenCopy) {
      expect(html).not.toContain(tag);
    }
  });
});
