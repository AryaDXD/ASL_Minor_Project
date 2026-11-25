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
  const percentage = Math.round(value * 100);

  return (
    <div
      className={`flex items-center justify-between space-x-3 bg-slate-900/90 border border-slate-800 rounded-lg px-3.5 py-2.5 ${className}`}
      data-testid="sensitivity-slider-container"
    >
      <label
        htmlFor="sensitivity-slider-input"
        className="flex items-center space-x-2 text-xs font-medium text-slate-300 flex-shrink-0"
      >
        <Sliders className="w-3.5 h-3.5 text-indigo-400" />
        <span>Sensitivity:</span>
        <span className="font-mono text-indigo-300 font-bold">{`${percentage}%`}</span>
      </label>

      <div className="flex items-center space-x-2.5 flex-1 max-w-xs">
        <input
          id="sensitivity-slider-input"
          type="range"
          min={MIN_SENSITIVITY_THRESHOLD}
          max={MAX_SENSITIVITY_THRESHOLD}
          step={THRESHOLD_STEP}
          value={value}
          onChange={(e) => onChange(parseFloat(e.target.value))}
          disabled={disabled}
          aria-label="Recognition sensitivity threshold slider"
          className="w-full accent-indigo-500 bg-slate-800 h-1.5 rounded-lg cursor-pointer disabled:opacity-50"
        />
        <button
          type="button"
          onClick={() => onChange(DEFAULT_SENSITIVITY_THRESHOLD)}
          disabled={disabled || Math.abs(value - DEFAULT_SENSITIVITY_THRESHOLD) < 1e-4}
          title="Reset sensitivity threshold to 70%"
          aria-label="Reset sensitivity threshold to default"
          className="p-1 text-slate-400 hover:text-slate-200 disabled:opacity-30 disabled:hover:text-slate-400 transition"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>
      </div>
    </div>
  );
};
