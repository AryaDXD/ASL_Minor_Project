import React, { useState } from 'react';
import { AlertCircle, BookOpen, Trash2 } from 'lucide-react';
import type { VocabClassificationResult } from '../types/inference';
import { LatencyBadge } from './LatencyBadge';

export interface VocabularyCardProps {
  result: VocabClassificationResult | null;
  isCameraActive: boolean;
  isVocabReady: boolean;
  error: string | null;
  recentGlosses: string[];
  onClearGlosses: () => void;
  className?: string;
}

export const VocabularyCard: React.FC<VocabularyCardProps> = ({
  result,
  isCameraActive,
  isVocabReady,
  error,
  recentGlosses,
  onClearGlosses,
  className = '',
}) => {
  const [isClearConfirmOpen, setIsClearConfirmOpen] = useState(false);

  const isStandby = !isCameraActive;
  const hasError = !isStandby && Boolean(error);
  const isLoading = !isStandby && !hasError && !isVocabReady;
  const hasResult = !isStandby && !hasError && isVocabReady && result !== null;
  const isUnknown = hasResult && result.isUnknown;
  const isAccepted =
    hasResult && !result.isUnknown && Boolean(result.predictedGloss);

  const confidence = hasResult ? result.confidence : 0;
  const confPct = hasResult
    ? Math.min(100, Math.max(0, Math.round(confidence * 100)))
    : 0;

  const getConfidenceTheme = () => {
    if (isUnknown) {
      return {
        bar: 'bg-amber-500',
        badge: 'bg-amber-950/80 border-amber-700 text-amber-400',
      };
    }
    if (confidence >= 0.75) {
      return {
        bar: 'bg-emerald-500',
        badge: 'bg-emerald-950/80 border-emerald-800 text-emerald-400',
      };
    }
    if (confidence >= 0.55) {
      return {
        bar: 'bg-cyan-500',
        badge: 'bg-cyan-950/80 border-cyan-700 text-cyan-400',
      };
    }
    return {
      bar: 'bg-amber-500',
      badge: 'bg-amber-950/80 border-amber-700 text-amber-400',
    };
  };

  const theme = getConfidenceTheme();
  const activeRunnerUps =
    hasResult && result.runnerUps ? result.runnerUps.slice(0, 3) : [];
  const placeholderCount = Math.max(0, 3 - activeRunnerUps.length);

  const glossText = result?.predictedGloss ?? '';
  const useLargeDisplay = glossText.length > 0 && glossText.length <= 10;

  const glossCountLabel =
    recentGlosses.length === 1
      ? '1 recognized gloss'
      : `${recentGlosses.length} recognized glosses`;

  return (
    <div
      className={`bg-slate-900 rounded-xl border border-slate-800 p-4 shadow-xl flex flex-col space-y-4 ${className}`}
      data-testid="vocabulary-card"
      role="region"
      aria-label="WLASL100 Isolated Vocabulary Recognition"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
        <div className="flex items-center gap-2">
          <BookOpen className="w-4 h-4 text-slate-400 flex-shrink-0" />
          <h3 className="text-sm font-semibold text-slate-200">
            WLASL100 Vocabulary
          </h3>
        </div>
        <LatencyBadge
          latencyMs={hasResult ? result.latencyMs : 0}
          fps={0}
          isIdle={!hasResult}
        />
      </div>

      {/* Main Gloss Display Stage */}
      <div
        className="flex items-center justify-center min-h-40 bg-slate-950 rounded-xl border border-slate-800 p-4 overflow-hidden"
        aria-live="polite"
      >
        {isStandby ? (
          <div
            className="flex flex-col items-center text-slate-400 text-center"
            data-testid="vocab-standby"
          >
            <span className="text-xs font-semibold text-slate-300">
              Camera Standby
            </span>
            <span className="text-xs font-normal text-slate-500 mt-1">
              Start camera feed to record isolated ASL vocabulary signs. Fingerspelling buffer is preserved.
            </span>
          </div>
        ) : hasError ? (
          <div
            className="flex flex-col items-center text-rose-400 text-xs font-semibold text-center px-4"
            data-testid="vocab-error"
          >
            <AlertCircle className="w-6 h-6 mb-2 text-rose-500" />
            <span>
              Vocabulary Engine Offline: Failed to load WLASL100 classifier in WASM worker. Reload page or verify local model assets.
            </span>
          </div>
        ) : isLoading ? (
          <span
            className="text-xs font-semibold text-slate-400 animate-pulse"
            data-testid="vocab-loading"
          >
            Loading Vocabulary Engine…
          </span>
        ) : isUnknown ? (
          <div
            className="flex flex-col items-center text-center space-y-2"
            data-testid="vocab-unknown"
          >
            <span
              className="px-2 py-1 rounded-full border text-xs font-semibold bg-amber-950/80 border-amber-700 text-amber-400"
              data-testid="vocab-unknown-badge"
            >
              Unknown / Other
            </span>
            <span
              className="text-sm font-normal text-amber-400 px-2"
              data-testid="vocab-unknown-reason"
            >
              {result.humanReason}
            </span>
          </div>
        ) : isAccepted ? (
          <div
            className="flex flex-col items-center text-center space-y-2 max-w-full"
            data-testid="vocab-accepted"
          >
            <span
              className={`${
                useLargeDisplay ? 'text-5xl' : 'text-xl'
              } font-semibold font-mono uppercase tracking-tight text-white break-words max-w-full`}
              data-testid="vocab-predicted-gloss"
            >
              {glossText}
            </span>
            <span
              className={`text-xs font-semibold px-2 py-1 rounded-full border font-mono tabular-nums ${theme.badge}`}
            >
              {`${confPct}% Confidence`}
            </span>
          </div>
        ) : (
          <div
            className="flex flex-col items-center text-slate-400 text-center"
            data-testid="vocab-ready"
          >
            <span className="text-xl font-semibold text-slate-300 font-mono">
              Ready for Isolated Sign
            </span>
            <span className="text-xs font-normal text-slate-400 mt-1 px-2">
              Hold Spacebar or press and hold Hold to Sign while performing a WLASL100 sign, then release to classify.
            </span>
          </div>
        )}
      </div>

      {/* Permanently mounted 8px (h-2) Confidence Progress Bar */}
      <div
        className="w-full bg-slate-800 rounded-full h-2 overflow-hidden"
        role="progressbar"
        aria-label="Vocabulary Classification Confidence"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={confPct}
        data-testid="vocab-confidence-bar-container"
      >
        <div
          className={`h-full transition-all duration-150 ${theme.bar} ${
            confPct <= 0 ? 'w-0 opacity-0' : 'opacity-100'
          }`}
          style={{ width: `${confPct}%` }}
          data-testid="vocab-confidence-bar-fill"
        />
      </div>

      {/* Clamped 3-column Top-3 Runner-ups */}
      <div className="space-y-2">
        <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider block">
          Top Candidates (Runner-ups)
        </span>
        <div
          className="grid grid-cols-3 gap-2"
          data-testid="vocab-runner-ups-container"
        >
          {activeRunnerUps.map((candidate, idx) => (
            <div
              key={candidate.label || idx}
              className="bg-slate-950 border border-slate-800 rounded-md px-2 py-2 flex items-center justify-between gap-1 text-xs"
              data-testid={`vocab-runner-up-${idx}`}
            >
              <span className="font-semibold text-slate-200 truncate uppercase font-mono">
                {candidate.label}
              </span>
              <span className="text-slate-400 font-mono text-xs font-semibold tabular-nums whitespace-nowrap">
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

      {/* Recent Recognized Gloss Chips + Clear Glosses inline confirmation */}
      <div className="border-t border-slate-800 pt-4 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
            Recent Glosses
          </span>
          <button
            type="button"
            disabled={recentGlosses.length === 0}
            onClick={() => setIsClearConfirmOpen(true)}
            aria-label="Clear Glosses"
            title="Clear Glosses"
            data-testid="clear-glosses-button"
            className="inline-flex items-center gap-1 px-2 py-1 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 transition"
          >
            <Trash2 className="w-4 h-4 text-slate-400 flex-shrink-0" />
            <span>Clear Glosses</span>
          </button>
        </div>

        {isClearConfirmOpen && recentGlosses.length > 0 && (
          <div
            className="bg-slate-950 border border-rose-600/60 rounded-lg p-2 flex flex-wrap items-center justify-between gap-2"
            data-testid="clear-glosses-confirm"
          >
            <span className="text-xs font-normal text-slate-200">
              {`Clear Glosses: Remove all ${glossCountLabel} from the recent list?`}
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  onClearGlosses();
                  setIsClearConfirmOpen(false);
                }}
                data-testid="confirm-clear-glosses"
                className="px-2 py-1 rounded text-xs font-semibold bg-rose-600 hover:bg-rose-500 text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              >
                Confirm Clear
              </button>
              <button
                type="button"
                onClick={() => setIsClearConfirmOpen(false)}
                data-testid="keep-glosses-button"
                className="px-2 py-1 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              >
                Keep Glosses
              </button>
            </div>
          </div>
        )}

        <div
          className="max-h-28 overflow-y-auto flex flex-wrap gap-2"
          data-testid="recent-glosses-list"
        >
          {recentGlosses.length === 0 ? (
            <span className="text-xs font-normal text-slate-500">
              No recognized glosses yet
            </span>
          ) : (
            recentGlosses.map((gloss, idx) => (
              <span
                key={`${gloss}-${idx}`}
                className="px-2 py-1 rounded-md bg-slate-950 border border-slate-800 text-slate-200 text-xs font-semibold font-mono uppercase"
              >
                {gloss}
              </span>
            ))
          )}
        </div>
      </div>
    </div>
  );
};
