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
    it('renders bounded range input with correct min, max, step, and value', () => {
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
    });

    it('renders percentage readout reflecting non-default threshold values', () => {
      const onChange = vi.fn();
      const html = renderToString(
        <SensitivitySlider value={0.85} onChange={onChange} />
      );

      expect(html).toContain('85%');
      expect(html).toContain('value="0.85"');
    });

    it('disables reset button when value equals default 0.70', () => {
      const onChange = vi.fn();
      const html = renderToString(
        <SensitivitySlider value={DEFAULT_SENSITIVITY_THRESHOLD} onChange={onChange} />
      );

      // Reset button should have disabled attribute
      expect(html).toContain('title="Reset sensitivity threshold to 70%"');
      expect(html).toMatch(/<button[^>]*disabled=""[^>]*title="Reset sensitivity threshold to 70%"/);
    });

    it('enables reset button when value differs from default', () => {
      const onChange = vi.fn();
      const html = renderToString(
        <SensitivitySlider value={0.55} onChange={onChange} />
      );

      expect(html).toContain('55%');
      expect(html).toContain('title="Reset sensitivity threshold to 70%"');
      // Button should not have disabled attribute when value != 0.70
      expect(html).not.toMatch(/<button[^>]*disabled=""[^>]*title="Reset sensitivity threshold to 70%"/);
    });

    it('disables both range input and reset button when disabled prop is true', () => {
      const onChange = vi.fn();
      const html = renderToString(
        <SensitivitySlider value={0.80} onChange={onChange} disabled={true} />
      );

      expect(html).toMatch(/<input[^>]*disabled=""/);
      expect(html).toMatch(/<button[^>]*disabled=""[^>]*title="Reset sensitivity threshold to 70%"/);
    });
  });

  describe('LatencyBadge', () => {
    it('renders CPU WASM inference latency formatted to 1 decimal place', () => {
      const html = renderToString(
        <LatencyBadge latencyMs={3.24} isIdle={false} />
      );

      expect(html).toContain('data-testid="latency-badge"');
      expect(html).toContain('3.2ms');
      expect(html).toContain('CPU WASM');
      expect(html).toContain('font-mono');
      expect(html).toContain('title="Client-side CPU WebAssembly execution latency"');
    });

    it('renders 0.0ms when isIdle is true', () => {
      const html = renderToString(
        <LatencyBadge latencyMs={5.6} isIdle={true} />
      );

      expect(html).toContain('0.0ms');
      expect(html).toContain('CPU WASM');
    });

    it('applies custom className when provided', () => {
      const html = renderToString(
        <LatencyBadge latencyMs={1.8} className="custom-test-class" />
      );

      expect(html).toContain('custom-test-class');
    });
  });
});
