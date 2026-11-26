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
  dwellProgress?: number;
  isRepeatGuarded?: boolean;
  isPaused?: boolean;
  fps?: number;
}

export const LiveAlphabetCard: React.FC<LiveAlphabetCardProps> = ({
  result,
  isReady,
  error,
  className = '',
  isCameraActive,
  dwellProgress = 0,
  isRepeatGuarded = false,
  isPaused = false,
  fps = 0,
}) => {
  const { predictedLabel, confidence, runnerUps, isIdle, latencyMs, source } =
    result;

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
        badge: 'bg-cyan-950/80 border-cyan-700 text-cyan-400',
      };
    }
    return {
      bar: 'bg-amber-500',
      text: 'text-amber-400',
      badge: 'bg-amber-950/80 border-amber-700 text-amber-400',
    };
  };

  // Standby guard MUST run BEFORE error/confidence evaluation (D-09, D-10)
  const isStandby = isCameraActive === false;
  const hasError = !isStandby && Boolean(error);
  const isLoading = !isStandby && !hasError && !isReady;

  // Distinguish worker-emitted resting 'nothing' (top1 excluded from runnerUps)
  // from sub-threshold active handshapes (top1 included at runnerUps[0] with prob === confidence).
  const isRestingNothing =
    !isStandby &&
    !hasError &&
    isReady &&
    (predictedLabel === 'nothing' ||
      (isIdle &&
        confidence > 0 &&
        (runnerUps.length === 0 ||
          runnerUps[0].probability < confidence - 1e-6)));

  const isUncertain =
    !isStandby &&
    !hasError &&
    isReady &&
    !isRestingNothing &&
    ((isIdle && confidence > 0) ||
      (!isIdle && predictedLabel === null && confidence > 0));

  const isPureIdle =
    !isStandby &&
    !hasError &&
    isReady &&
    !isRestingNothing &&
    !isUncertain &&
    isIdle &&
    confidence === 0;

  const isActivePrediction =
    !isStandby &&
    !hasError &&
    isReady &&
    !isRestingNothing &&
    !isUncertain &&
    !isPureIdle;

  const isDynamic = isActivePrediction && source === 'dynamic';
  const theme = getConfidenceTheme(isStandby ? 0 : confidence);

  // Confidence bar state (permanently mounted h-2 track for 0px layout shift)
  const isConfInactive =
    isStandby ||
    hasError ||
    isLoading ||
    isPureIdle ||
    isRestingNothing ||
    confidence <= 0;
  const confPct = isConfInactive
    ? 0
    : Math.min(100, Math.max(0, Math.round(confidence * 100)));

  // Dwell-to-commit bar state (permanently mounted h-2 track for 0px layout shift)
  const isDwellBaseInactive =
    isStandby ||
    hasError ||
    isLoading ||
    isPureIdle ||
    isRestingNothing ||
    isPaused;
  const dwellPct = isDwellBaseInactive
    ? 0
    : isDynamic
      ? 100
      : Math.min(100, Math.max(0, Math.round(dwellProgress * 100)));
  const isDwellInactive = dwellPct <= 0;

  // Clamped runner-ups (always exactly 3 columns; Standby clears stale runner-ups)
  const activeRunnerUps = isStandby
    ? []
    : runnerUps
      ? runnerUps.slice(0, 3)
      : [];
  const placeholderCount = Math.max(0, 3 - activeRunnerUps.length);

  return (
    <div
      className={`bg-slate-900 rounded-xl border border-slate-800 p-4 shadow-xl flex flex-col space-y-4 ${className}`}
      data-testid="live-alphabet-card"
      role="region"
      aria-label="Real-time ASL Alphabet Recognition"
    >
      {/* Header with Title and CPU Latency Telemetry Badge */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
        <div className="flex items-center gap-2">
          <Activity className="w-4 h-4 text-slate-400 flex-shrink-0" />
          <h3 className="text-sm font-semibold text-slate-200">
            Alphabet Recognition
          </h3>
        </div>
        <LatencyBadge
          latencyMs={isStandby ? 0 : latencyMs}
          fps={isStandby || isPureIdle ? 0 : fps}
          isIdle={isStandby || isPureIdle}
        />
      </div>

      {/* Main Glyph Display Area (48px Display / fixed h-40 for 0px vertical shift) */}
      <div
        className="flex items-center justify-center h-40 bg-slate-950 rounded-lg border border-slate-800 relative px-4"
        aria-live="polite"
      >
        {isStandby ? (
          <div
            className="flex flex-col items-center text-slate-400 text-center"
            data-testid="recognition-standby"
          >
            <span className="text-xs font-semibold text-slate-300">
              Camera Standby
            </span>
            <span className="text-xs font-normal text-slate-500 mt-1">
              Start camera feed to resume live hand tracking and fingerspelling. Accumulated buffer text is preserved.
            </span>
          </div>
        ) : hasError ? (
          <div
            className="flex flex-col items-center text-rose-400 text-xs font-semibold text-center px-4"
            data-testid="recognition-error"
          >
            <AlertCircle className="w-6 h-6 mb-1 text-rose-500" />
            <span>
              Inference Engine Offline: WASM worker failed to evaluate neural network. Reload page or verify WebAssembly SIMD support in your browser.
            </span>
          </div>
        ) : isLoading ? (
          <span
            className="text-xs font-semibold text-slate-400 animate-pulse"
            data-testid="recognition-loading"
          >
            Initializing WASM Engine...
          </span>
        ) : isRestingNothing ? (
          <div
            className="flex flex-col items-center text-slate-300 text-center"
            data-testid="recognition-resting"
          >
            <span className="text-xl font-semibold text-slate-300 font-mono">
              Resting / Transition
            </span>
            <span className="text-xs font-normal text-slate-400 mt-1 px-4 text-center">
              Hand relaxed or moving between letters. Hold a target letter pose or trace J / Z.
            </span>
          </div>
        ) : isUncertain ? (
          <div
            className="flex flex-col items-center text-amber-400 text-center"
            data-testid="recognition-uncertain"
          >
            <span className="text-xl font-semibold text-amber-400 font-mono">
              Uncertain Handshape
            </span>
            <span className="text-xs font-normal text-amber-400/80 mt-1 px-4 text-center">
              Handshape confidence is below the sensitivity threshold. Hold hand steady or adjust webcam lighting.
            </span>
          </div>
        ) : isPureIdle ? (
          <div
            className="flex flex-col items-center text-slate-400 text-center"
            data-testid="recognition-idle"
          >
            <span className="text-xl font-semibold text-slate-400 font-mono">
              No Hand Detected
            </span>
            <span className="text-xs font-normal text-slate-500 mt-1 px-4 text-center">
              Position hand within the webcam frame to initiate real-time ASL fingerspelling recognition.
            </span>
          </div>
        ) : (
          <div className="flex flex-col items-center">
            {isDynamic && (
              <span
                className="bg-cyan-950/80 border border-cyan-700 text-cyan-400 px-2 py-1 text-xs font-semibold rounded-full mb-1"
                data-testid="dynamic-stroke-badge"
              >
                Dynamic Stroke • Instant Commit
              </span>
            )}
            {/* T-03-07 mitigation: pure JSX text child node binding */}
            <span
              className="text-5xl font-semibold tracking-tight text-white font-mono"
              data-testid="predicted-letter-glyph"
            >
              {predictedLabel}
            </span>
            <span
              className={`text-xs font-semibold mt-1 px-2 py-1 rounded-full border ${theme.badge}`}
            >
              {`${Math.round(confidence * 100)}% Confidence`}
            </span>
            {isRepeatGuarded && (
              <span
                className="text-xs font-semibold text-slate-400 mt-1 text-center"
                data-testid="repeat-guard-label"
              >
                Repeat Guard: Release or slide slightly to repeat
              </span>
            )}
          </div>
        )}
      </div>

      {/* Permanently Mounted Dual 8px (h-2) Progress Tracks (0px vertical layout shift) */}
      <div className="space-y-2" data-testid="progress-tracks">
        <div
          className="w-full bg-slate-800 rounded-full h-2 overflow-hidden"
          role="progressbar"
          aria-label="Classification Confidence"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={confPct}
          data-testid="confidence-bar-container"
        >
          <div
            className={`h-full transition-all duration-150 ${theme.bar} ${
              isConfInactive ? 'w-0 opacity-0' : 'opacity-100'
            }`}
            style={{ width: `${confPct}%` }}
            data-testid="confidence-bar-fill"
          />
        </div>

        <div
          className="w-full bg-slate-800 rounded-full h-2 overflow-hidden"
          role="progressbar"
          aria-label="Dwell to Commit Progress"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={dwellPct}
          data-testid="dwell-bar-container"
        >
          <div
            className={`h-full transition-all duration-75 ${
              isDynamic && !isDwellInactive ? 'bg-emerald-500' : 'bg-indigo-600'
            } ${isDwellInactive ? 'w-0 opacity-0' : 'opacity-100'}`}
            style={{ width: `${dwellPct}%` }}
            data-testid="dwell-bar-fill"
          />
        </div>
      </div>

      {/* Top-3 Candidate Runner-ups */}
      <div className="space-y-2">
        <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider block">
          Top Candidates (Runner-ups)
        </span>
        <div
          className="grid grid-cols-3 gap-2"
          data-testid="runner-ups-container"
        >
          {activeRunnerUps.map((candidate, idx) => (
            <div
              key={candidate.label || idx}
              className="bg-slate-950/70 border border-slate-800 rounded-md px-2 py-2 flex items-center justify-between text-xs"
              data-testid={`runner-up-${idx}`}
            >
              {/* T-03-07 mitigation: pure JSX text child node */}
              <span className="font-semibold text-slate-200">
                {candidate.label}
              </span>
              <span className="text-slate-400 font-mono text-xs font-semibold tabular-nums">
                {`${Math.round(candidate.probability * 100)}%`}
              </span>
            </div>
          ))}
          {Array.from({ length: placeholderCount }).map((_, idx) => (
            <div
              key={`placeholder-${idx}`}
              className="bg-slate-950/40 border border-slate-800/60 rounded-md px-2 py-2 text-center text-slate-600 text-xs font-semibold tabular-nums"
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
