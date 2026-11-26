import React from 'react';
import { Sliders, RotateCcw } from 'lucide-react';
import {
  DEFAULT_SENSITIVITY_THRESHOLD,
  MIN_SENSITIVITY_THRESHOLD,
  MAX_SENSITIVITY_THRESHOLD,
  THRESHOLD_STEP,
} from '../types/inference';

export interface SensitivitySliderProps {
  value: number;
  onChange: (newValue: number) => void;
  disabled?: boolean;
  className?: string;
}

export const SensitivitySlider: React.FC<SensitivitySliderProps> = ({
  value,
  onChange,
  disabled = false,
  className = '',
}) => {
  const clampedValue = Math.min(
    MAX_SENSITIVITY_THRESHOLD,
    Math.max(MIN_SENSITIVITY_THRESHOLD, value)
  );
  const percentage = Math.round(clampedValue * 100);
  const fillPct =
    Math.round(
      ((clampedValue - MIN_SENSITIVITY_THRESHOLD) /
        (MAX_SENSITIVITY_THRESHOLD - MIN_SENSITIVITY_THRESHOLD)) *
        1000
    ) / 10;

  return (
    <div
      className={`flex flex-wrap items-center justify-between gap-4 bg-slate-900/90 border border-slate-800 rounded-lg px-4 py-2 ${className}`}
      data-testid="sensitivity-slider-container"
    >
      <label
        htmlFor="sensitivity-slider-input"
        className="flex items-center gap-2 text-xs font-semibold text-slate-300 flex-shrink-0"
      >
        <Sliders className="w-4 h-4 text-slate-400 flex-shrink-0" />
        <span>Sensitivity:</span>
        <span className="text-slate-200 font-mono text-xs font-semibold tabular-nums whitespace-nowrap">
          {`${percentage}%`}
        </span>
      </label>

      <div className="flex items-center gap-2 flex-1 max-w-xs">
        <input
          id="sensitivity-slider-input"
          type="range"
          min={MIN_SENSITIVITY_THRESHOLD}
          max={MAX_SENSITIVITY_THRESHOLD}
          step={THRESHOLD_STEP}
          value={clampedValue}
          onChange={(e) => onChange(parseFloat(e.target.value))}
          disabled={disabled}
          aria-label="Recognition sensitivity threshold slider"
          style={{
            background: `linear-gradient(to right, #4f46e5 0%, #4f46e5 ${fillPct}%, #1e293b ${fillPct}%, #1e293b 100%)`,
          }}
          className="w-full accent-indigo-600 h-2 rounded-lg appearance-none cursor-pointer disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
        />
        <button
          type="button"
          onClick={() => onChange(DEFAULT_SENSITIVITY_THRESHOLD)}
          disabled={
            disabled ||
            Math.abs(clampedValue - DEFAULT_SENSITIVITY_THRESHOLD) < 1e-4
          }
          title="Reset Sensitivity Threshold"
          aria-label="Reset Sensitivity Threshold"
          className="p-1 text-slate-400 hover:text-slate-200 disabled:opacity-30 disabled:hover:text-slate-400 rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 transition"
        >
          <RotateCcw className="w-4 h-4" />
        </button>
      </div>
    </div>
  );
};
