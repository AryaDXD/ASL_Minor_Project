import { describe, it, expect, vi, beforeEach } from 'vitest';
import { renderToString } from 'react-dom/server';
import { App } from '../App';

describe('Dashboard Integration: Alphabet Recognition & Layout Hierarchy', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('renders the complete split-view layout with camera section and recognition right column', () => {
    const html = renderToString(<App />);

    // Left column: Camera feed section (7 cols)
    expect(html).toContain('lg:col-span-7');
    expect(html).toContain('Webcam Ingestion &amp; Skeleton');

    // Right column: Alphabet recognition & inspector (5 cols)
    expect(html).toContain('lg:col-span-5');
    expect(html).toContain('data-testid="live-alphabet-card"');
    expect(html).toContain('data-testid="sensitivity-slider-container"');
    expect(html).toContain('data-testid="normalization-inspector"');
  });

  it('positions LiveAlphabetCard prominently at the top of the right column per D-07', () => {
    const html = renderToString(<App />);

    const liveCardIndex = html.indexOf('data-testid="live-alphabet-card"');
    const sliderIndex = html.indexOf('data-testid="sensitivity-slider-container"');
    const inspectorIndex = html.indexOf('data-testid="normalization-inspector"');

    expect(liveCardIndex).toBeGreaterThan(-1);
    expect(sliderIndex).toBeGreaterThan(-1);
    expect(inspectorIndex).toBeGreaterThan(-1);

    // D-07 Contract: LiveAlphabetCard MUST appear first, followed by SensitivitySlider, then NormalizationInspector
    expect(liveCardIndex).toBeLessThan(sliderIndex);
    expect(sliderIndex).toBeLessThan(inspectorIndex);
  });

  it('renders NormalizationInspector in a collapsed state by default per D-07', () => {
    const html = renderToString(<App />);

    // Inspector toggle button should indicate collapsed state
    expect(html).toContain('aria-expanded="false"');
    expect(html).toContain('Live Normalization Inspector');
    expect(html).toContain('128 floats');

    // When collapsed, detailed sub-panels are not rendered
    expect(html).not.toContain('data-testid="hand-presence-left"');
    expect(html).not.toContain('data-testid="palm-denominator"');
    expect(html).not.toContain('data-testid="origin-check"');
  });

  it('initializes SensitivitySlider with DEFAULT_SENSITIVITY_THRESHOLD (70%) per D-04', () => {
    const html = renderToString(<App />);

    expect(html).toContain('Sensitivity:');
    expect(html).toContain('70%');
    expect(html).toContain('value="0.7"');
    expect(html).toContain('min="0.5"');
    expect(html).toContain('max="0.9"');
    expect(html).toContain('step="0.05"');
  });

  it('displays CPU WASM latency telemetry badge in LiveAlphabetCard header per D-09', () => {
    const html = renderToString(<App />);

    expect(html).toContain('data-testid="latency-badge"');
    expect(html).toContain('CPU WASM');
  });
});
