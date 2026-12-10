import React from 'react';
import type { RecognitionMode } from '../types/inference';

export interface ModeSwitcherProps {
  mode: RecognitionMode;
  onModeChange: (mode: RecognitionMode) => void;
  className?: string;
}

const MODE_OPTIONS: Array<{
  id: RecognitionMode;
  label: string;
  ariaLabel: string;
}> = [
  {
    id: 'fingerspelling',
    label: 'Fingerspelling',
    ariaLabel: 'Switch to Fingerspelling Mode',
  },
  {
    id: 'vocabulary',
    label: 'Vocabulary',
    ariaLabel: 'Switch to Vocabulary Mode',
  },
];

export const ModeSwitcher: React.FC<ModeSwitcherProps> = ({
  mode,
  onModeChange,
  className = '',
}) => {
  return (
    <div
      className={`bg-slate-900 rounded-xl border border-slate-800 px-4 py-2 flex flex-wrap items-center justify-between gap-2 ${className}`}
      data-testid="mode-switcher"
    >
      <span className="text-xs font-semibold text-slate-400">
        Recognition Mode
      </span>
      <div
        className="inline-flex flex-wrap items-center gap-1 bg-slate-950 border border-slate-800 rounded-lg p-1"
        role="group"
        aria-label="Recognition Mode"
      >
        {MODE_OPTIONS.map((option) => {
          const isActive = mode === option.id;
          return (
            <button
              key={option.id}
              type="button"
              onClick={() => onModeChange(option.id)}
              aria-pressed={isActive}
              aria-label={option.ariaLabel}
              title={option.ariaLabel}
              data-testid={`mode-tab-${option.id}`}
              className={`px-4 py-1 rounded-md text-xs font-semibold transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                isActive
                  ? 'bg-indigo-600 text-white'
                  : 'text-slate-300 hover:text-white hover:bg-slate-800'
              }`}
            >
              {option.label}
            </button>
          );
        })}
      </div>
    </div>
  );
};
