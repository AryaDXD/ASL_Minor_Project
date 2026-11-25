import React from 'react';
import { Activity, AlertCircle } from 'lucide-react';
import type { ClassificationResult } from '../types/inference';
import { LatencyBadge } from './LatencyBadge';

export interface LiveAlphabetCardProps {
  result: ClassificationResult;
  isReady: boolean;
  error: string | null;
  className?: string;
  isCameraActive?: boolean;
}

export const LiveAlphabetCard: React.FC<LiveAlphabetCardProps> = ({
  result,
  isReady,
  error,
  className = '',
  isCameraActive,
}) => {
  const { predictedLabel, confidence, runnerUps, isIdle, latencyMs } = result;

  // Semantic color coding per UI-SPEC.md lines 72-76
  const getConfidenceTheme = (conf: number) => {
    if (conf >= 0.85) {
      return {
        bar: 'bg-emerald-500',
        text: 'text-emerald-400',
        badge: 'bg-emerald-950/80 border-emerald-800 text-emerald-400',
      };
    }
    if (conf >= 0.70) {
      return {
        bar: 'bg-cyan-500',
        text: 'text-cyan-400',
        badge: 'bg-cyan-950/80 border-cyan-800 text-cyan-400',
      };
    }
    return {
      bar: 'bg-amber-500',
      text: 'text-amber-400',
      badge: 'bg-amber-950/80 border-amber-800 text-amber-400',
    };
  };

  const theme = getConfidenceTheme(confidence);

  // Distinguish empty / zero-presence idle from sub-threshold uncertain (WR-06 fix)
  const isUncertain =
    (isIdle && confidence > 0) ||
    (!isIdle && predictedLabel === null && confidence > 0);

  const isPureIdle = isIdle && !isUncertain;

  // Clamped runner-ups (always exactly 3 columns)
  const activeRunnerUps = runnerUps ? runnerUps.slice(0, 3) : [];
  const placeholderCount = Math.max(0, 3 - activeRunnerUps.length);

  return (
    <div
      className={`bg-slate-900 rounded-xl border border-slate-800 p-5 shadow-xl flex flex-col space-y-4 ${className}`}
      data-testid="live-alphabet-card"
      role="region"
      aria-label="Real-time ASL Alphabet Recognition"
    >
      {/* Header with Title and CPU Latency Telemetry Badge (D-09) */}
      <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
        <div className="flex items-center space-x-2">
          <Activity className="w-4 h-4 text-indigo-400" />
          <h3 className="text-sm font-semibold text-slate-200">Alphabet Recognition</h3>
        </div>
        <LatencyBadge latencyMs={latencyMs} isIdle={isPureIdle} />
      </div>

      {/* Main Glyph Display Area (D-06, UI-SPEC 48px display) */}
      <div className="flex items-center justify-center h-32 bg-slate-950/60 rounded-lg border border-slate-800 relative">
        {error ? (
          <div className="flex flex-col items-center text-rose-400 text-xs text-center px-4" data-testid="recognition-error">
            <AlertCircle className="w-6 h-6 mb-1 text-rose-500" />
            <span>{`Inference Error: ${error}`}</span>
          </div>
        ) : isCameraActive === false ? (
          <span className="text-xs text-slate-500" data-testid="recognition-standby">
            Camera Standby
          </span>
        ) : !isReady ? (
          <span className="text-xs text-slate-500 animate-pulse" data-testid="recognition-loading">
            Initializing WASM Engine...
          </span>
        ) : isUncertain ? (
          <div className="flex flex-col items-center text-amber-500" data-testid="recognition-uncertain">
            <span className="text-3xl font-bold tracking-wider text-amber-500 font-mono">UNCERTAIN</span>
            <span className="text-[11px] text-amber-400/80 mt-1">Handshape confidence below threshold</span>
          </div>
        ) : isPureIdle ? (
          <div className="flex flex-col items-center text-slate-500" data-testid="recognition-idle">
            <span className="text-3xl font-bold tracking-wider text-slate-600 font-mono">IDLE</span>
            <span className="text-[11px] text-slate-500 mt-1">Position hand in camera frame</span>
          </div>
        ) : (
          <div className="flex flex-col items-center">
            {/* T-02-07 mitigation: pure JSX text child node binding */}
            <span
              className="text-6xl font-black tracking-tight text-white font-mono drop-shadow"
              data-testid="predicted-letter-glyph"
            >
              {predictedLabel}
            </span>
            <span className={`text-xs font-semibold mt-1 px-2.5 py-0.5 rounded-full border ${theme.badge}`}>
              {`${Math.round(confidence * 100)}% Confidence`}
            </span>
          </div>
        )}
      </div>

      {/* Confidence Progress Bar */}
      {!isPureIdle && !error && isReady && confidence > 0 && (
        <div className="w-full bg-slate-800 rounded-full h-1.5 overflow-hidden" data-testid="confidence-bar-container">
          <div
            className={`h-full transition-all duration-150 ${theme.bar}`}
            style={{ width: `${Math.min(100, Math.max(0, confidence * 100))}%` }}
            data-testid="confidence-bar-fill"
          />
        </div>
      )}

      {/* Top-3 Candidate Runner-ups (D-06) */}
      <div className="space-y-1.5 pt-1">
        <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider block">
          Top Candidates (Runner-ups)
        </span>
        <div className="grid grid-cols-3 gap-2" data-testid="runner-ups-container">
          {activeRunnerUps.map((candidate, idx) => (
            <div
              key={candidate.label || idx}
              className="bg-slate-950/70 border border-slate-800 rounded-md px-2 py-1.5 flex items-center justify-between text-xs"
              data-testid={`runner-up-${idx}`}
            >
              {/* T-02-07 mitigation: pure JSX text child node */}
              <span className="font-bold text-slate-200">{candidate.label}</span>
              <span className="text-slate-400 font-mono text-[11px]">
                {`${Math.round(candidate.probability * 100)}%`}
              </span>
            </div>
          ))}
          {Array.from({ length: placeholderCount }).map((_, idx) => (
            <div
              key={`placeholder-${idx}`}
              className="bg-slate-950/40 border border-slate-800/60 rounded-md px-2 py-1.5 text-center text-slate-600 text-[11px]"
              data-testid={`runner-up-placeholder-${idx}`}
            >
              —
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
