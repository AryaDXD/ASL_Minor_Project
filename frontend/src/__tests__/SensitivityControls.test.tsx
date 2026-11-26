import { describe, it, expect, vi } from 'vitest';
import { renderToString } from 'react-dom/server';
import { SensitivitySlider } from '../components/SensitivitySlider';
import { LatencyBadge } from '../components/LatencyBadge';
import {
  DEFAULT_SENSITIVITY_THRESHOLD,
  MIN_SENSITIVITY_THRESHOLD,
  MAX_SENSITIVITY_THRESHOLD,
  THRESHOLD_STEP,
} from '../types/inference';

describe('SensitivityControls Components', () => {
  describe('SensitivitySlider', () => {
    it('renders bounded range input with #4f46e5 filled active track, tabular-nums, and 4px spacing', () => {
      const onChange = vi.fn();
      const html = renderToString(
        <SensitivitySlider value={0.70} onChange={onChange} />
      );

      expect(html).toContain('data-testid="sensitivity-slider-container"');
      expect(html).toContain('Sensitivity:');
      expect(html).toContain('70%');
      expect(html).toContain(`min="${MIN_SENSITIVITY_THRESHOLD}"`);
      expect(html).toContain(`max="${MAX_SENSITIVITY_THRESHOLD}"`);
      expect(html).toContain(`step="${THRESHOLD_STEP}"`);
      expect(html).toContain('value="0.7"');
      expect(html).toContain('aria-label="Recognition sensitivity threshold slider"');
      expect(html).toContain('#4f46e5 0%, #4f46e5 50%, #1e293b 50%, #1e293b 100%');
      expect(html).toContain('tabular-nums');
      expect(html).toContain('font-semibold');
      expect(html).toContain('px-4 py-2');
      expect(html).toContain('h-2');
      expect(html).toContain('w-4 h-4');
      expect(html).not.toContain('font-medium');
      expect(html).not.toContain('font-bold');
      expect(html).not.toContain('px-3.5');
      expect(html).not.toContain('py-2.5');
      expect(html).not.toContain('h-1.5');
      expect(html).not.toContain('w-3.5');
      expect(html).not.toContain('space-x-2.5');
    });

    it('renders percentage readout and clamped value for non-default and out-of-range thresholds', () => {
      const onChange = vi.fn();
      const html = renderToString(
        <SensitivitySlider value={0.85} onChange={onChange} />
      );

      expect(html).toContain('85%');
      expect(html).toContain('value="0.85"');
      expect(html).toContain('#4f46e5 87.5%');

      const clampedHighHtml = renderToString(
        <SensitivitySlider value={1.25} onChange={onChange} />
      );
      expect(clampedHighHtml).toContain('90%');
      expect(clampedHighHtml).toContain('value="0.9"');

      const clampedLowHtml = renderToString(
        <SensitivitySlider value={0.2} onChange={onChange} />
      );
      expect(clampedLowHtml).toContain('50%');
      expect(clampedLowHtml).toContain('value="0.5"');
    });

    it('disables reset button when value equals default 0.70', () => {
      const onChange = vi.fn();
      const html = renderToString(
        <SensitivitySlider value={DEFAULT_SENSITIVITY_THRESHOLD} onChange={onChange} />
      );

      expect(html).toContain('title="Reset Sensitivity Threshold"');
      expect(html).toContain('aria-label="Reset Sensitivity Threshold"');
      expect(html).toMatch(/<button[^>]*disabled=""[^>]*title="Reset Sensitivity Threshold"/);
    });

    it('enables reset button when value differs from default', () => {
      const onChange = vi.fn();
      const html = renderToString(
        <SensitivitySlider value={0.55} onChange={onChange} />
      );

      expect(html).toContain('55%');
      expect(html).toContain('title="Reset Sensitivity Threshold"');
      expect(html).not.toMatch(/<button[^>]*disabled=""[^>]*title="Reset Sensitivity Threshold"/);
    });

    it('disables both range input and reset button when disabled prop is true', () => {
      const onChange = vi.fn();
      const html = renderToString(
        <SensitivitySlider value={0.80} onChange={onChange} disabled={true} />
      );

      expect(html).toMatch(/<input[^>]*disabled=""/);
      expect(html).toMatch(/<button[^>]*disabled=""[^>]*title="Reset Sensitivity Threshold"/);
    });
  });

  describe('LatencyBadge', () => {
    it('renders CPU WASM inference latency and FPS formatted with tabular-nums', () => {
      const html = renderToString(
        <LatencyBadge latencyMs={3.24} isIdle={false} />
      );

      expect(html).toContain('data-testid="latency-badge"');
      expect(html).toContain('Inference: 3.2ms • 0 FPS • CPU WASM');
      expect(html).toContain('font-mono');
      expect(html).toContain('tabular-nums');
      expect(html).toContain('text-xs font-semibold');
      expect(html).toContain('title="Client-side CPU WebAssembly execution latency"');
      expect(html).not.toContain('text-[11px]');
      expect(html).not.toContain('px-2.5');
      expect(html).not.toContain('space-x-1.5');
      expect(html).not.toContain('w-3 ');

      const fpsHtml = renderToString(
        <LatencyBadge latencyMs={3.24} fps={29.4} isIdle={false} />
      );
      expect(fpsHtml).toContain('Inference: 3.2ms • 29 FPS • CPU WASM');
    });

    it('renders 0.0ms and 0 FPS when isIdle is true', () => {
      const html = renderToString(
        <LatencyBadge latencyMs={5.6} fps={28} isIdle={true} />
      );

      expect(html).toContain('Inference: 0.0ms • 0 FPS • CPU WASM');
    });

    it('applies custom className when provided', () => {
      const html = renderToString(
        <LatencyBadge latencyMs={1.8} className="custom-test-class" />
      );

      expect(html).toContain('custom-test-class');
    });
  });
});
