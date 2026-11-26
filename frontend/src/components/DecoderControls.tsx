import React from 'react';
import { Volume2, VolumeX } from 'lucide-react';
import { SPEED_PRESETS, type SpeedPresetId } from '../types/inference';

export interface DecoderControlsProps {
  presetId: SpeedPresetId;
  onPresetChange: (presetId: SpeedPresetId) => void;
  soundEnabled: boolean;
  onToggleSound: () => void;
  className?: string;
}

const ORDERED_PRESET_IDS: SpeedPresetId[] = ['fast', 'balanced', 'deliberate'];

export const DecoderControls: React.FC<DecoderControlsProps> = ({
  presetId,
  onPresetChange,
  soundEnabled,
  onToggleSound,
  className = '',
}) => {
  const soundLabel = soundEnabled ? 'Mute Commit Sound' : 'Enable Commit Sound';

  return (
    <div
      className={`px-4 py-2 flex flex-wrap items-center justify-between gap-2 bg-slate-900/90 border border-slate-800 rounded-lg ${className}`}
      data-testid="decoder-controls"
    >
      <div
        className="flex flex-wrap items-center gap-2"
        role="group"
        aria-label="Speed Preset Selector"
      >
        <span className="text-xs font-semibold text-slate-400">Speed:</span>
        {ORDERED_PRESET_IDS.map((id) => {
          const preset = SPEED_PRESETS[id];
          const isActive = presetId === id;
          return (
            <button
              key={id}
              type="button"
              onClick={() => onPresetChange(id)}
              aria-pressed={isActive}
              data-testid={`speed-preset-${id}`}
              className={`px-2 py-1 rounded text-xs font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                isActive
                  ? 'bg-indigo-600 text-white'
                  : 'bg-slate-800 hover:bg-slate-700 text-slate-300'
              }`}
            >
              {preset.label}
            </button>
          );
        })}
      </div>

      <button
        type="button"
        onClick={onToggleSound}
        aria-label={soundLabel}
        title={soundLabel}
        aria-pressed={soundEnabled}
        data-testid="sound-toggle-btn"
        className="inline-flex items-center px-2 py-1 gap-1 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
      >
        {soundEnabled ? (
          <Volume2 className="w-4 h-4 text-emerald-400 flex-shrink-0" />
        ) : (
          <VolumeX className="w-4 h-4 text-slate-400 flex-shrink-0" />
        )}
        <span>{soundEnabled ? 'Sound On' : 'Muted'}</span>
      </button>
    </div>
  );
};
