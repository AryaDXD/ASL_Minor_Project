import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  Copy,
  HelpCircle,
  Sparkles,
  Square,
  Volume2,
} from 'lucide-react';
import type { InterpretationResult, SpeechRate } from '../types/interpret';

const SPEECH_RATES: readonly SpeechRate[] = [0.8, 1.0, 1.2];

export interface InterpretationPanelProps {
  tokenCount: number;
  result: InterpretationResult | null;
  isLoading: boolean;
  isStale: boolean;
  errorMessage: string | null;
  onInterpret: () => void;
  isTtsSupported: boolean;
  isSpeaking: boolean;
  speechRate: SpeechRate;
  onSpeechRateChange: (rate: SpeechRate) => void;
  onToggleTts: () => void;
  className?: string;
}

export const InterpretationPanel: React.FC<InterpretationPanelProps> = ({
  tokenCount,
  result,
  isLoading,
  isStale,
  errorMessage,
  onInterpret,
  isTtsSupported,
  isSpeaking,
  speechRate,
  onSpeechRateChange,
  onToggleTts,
  className = '',
}) => {
  const [copied, setCopied] = useState<boolean>(false);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const handleCopy = async () => {
    if (!result?.interpretation) return;
    try {
      if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(result.interpretation);
        setCopied(true);
        if (copyTimerRef.current !== null) {
          clearTimeout(copyTimerRef.current);
        }
        copyTimerRef.current = setTimeout(() => {
          setCopied(false);
        }, 2000);
      }
    } catch {
      // Clipboard permission denied or unavailable; ignore gracefully
    }
  };

  const hasResult = result !== null;
  const canSpeak = isTtsSupported && hasResult && result.interpretation.trim().length > 0;

  return (
    <section
      className={`bg-slate-900 rounded-xl border border-slate-800 p-4 shadow-xl flex flex-col space-y-4 overflow-hidden ${className}`}
      data-testid="interpretation-panel"
      aria-label="AI Interpretation"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-4">
        <div className="flex flex-wrap items-center gap-2">
          <span
            className="inline-flex items-center gap-1 px-2 py-1 rounded text-xs font-semibold bg-indigo-950/80 border border-indigo-800 text-indigo-300"
            data-testid="ai-interpretation-badge"
          >
            <Sparkles className="w-4 h-4 flex-shrink-0 text-slate-300" />
            <span>AI Interpretation</span>
          </span>

          {result && (
            <span
              className="px-2 py-1 rounded font-mono text-xs font-semibold bg-slate-950 border border-slate-800 text-slate-300"
              data-testid="interpretation-model-badge"
            >
              {result.mock_mode ? 'Mock Mode' : result.model}
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={onInterpret}
          disabled={tokenCount === 0 || isLoading}
          data-testid="interpret-with-ai-btn"
          className="inline-flex items-center justify-center min-h-12 px-4 py-2 gap-2 rounded-lg text-sm font-semibold bg-indigo-600 hover:bg-indigo-500 text-white disabled:opacity-40 disabled:pointer-events-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
        >
          <Sparkles className="w-4 h-4 flex-shrink-0 text-white" />
          <span>{isLoading ? 'Interpreting…' : 'Interpret with AI'}</span>
        </button>
      </div>

      {/* Stale Banner */}
      {isStale && (
        <div
          className="bg-amber-950/80 border border-amber-700 text-amber-400 rounded-lg px-4 py-2 text-xs font-semibold flex items-center gap-2"
          role="status"
          data-testid="interpretation-stale-banner"
        >
          <AlertTriangle className="w-4 h-4 flex-shrink-0" />
          <span>Outdated — tokens modified</span>
        </div>
      )}

      {/* Main Stage */}
      <div
        className="bg-slate-950 rounded-xl border border-slate-800 p-4 space-y-4"
        aria-live="polite"
        data-testid="interpretation-stage"
      >
        {errorMessage ? (
          <div
            className="bg-rose-950/80 border border-rose-700 text-rose-400 rounded-lg p-4 text-sm font-normal break-words"
            role="alert"
            data-testid="interpretation-error-alert"
          >
            {errorMessage}
          </div>
        ) : null}

        {result ? (
          <div className="space-y-4" data-testid="interpretation-populated">
            <p
              className="text-xl font-semibold text-slate-100 break-words"
              data-testid="interpretation-output-text"
            >
              {result.interpretation}
            </p>

            {result.low_confidence_tokens.length > 0 && (
              <div
                className="space-y-2"
                data-testid="interpretation-low-confidence-tokens"
              >
                <p className="text-xs font-semibold text-amber-400">
                  Low-Confidence Tokens Flagged
                </p>
                <div className="flex flex-wrap gap-2">
                  {result.low_confidence_tokens.map((tok, idx) => (
                    <span
                      key={`${tok}-${idx}`}
                      className="px-2 py-1 rounded font-mono text-xs font-semibold bg-amber-950/80 border border-amber-700 text-amber-400 break-words"
                    >
                      {tok}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {result.ambiguity_notes.length > 0 && (
              <div
                className="bg-slate-900 border border-slate-800 rounded-lg p-4 space-y-2"
                data-testid="interpretation-ambiguity-notes"
              >
                <p className="text-xs font-semibold text-slate-300">
                  Ambiguity Notes
                </p>
                <ul className="space-y-1 text-sm font-normal text-slate-300 list-disc pl-4">
                  {result.ambiguity_notes.map((note, idx) => (
                    <li key={idx} className="break-words">
                      {note}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {result.clarification_question &&
              result.clarification_question.trim().length > 0 && (
                <div
                  className="bg-slate-900 border border-slate-800 rounded-lg p-4 flex items-start gap-2"
                  data-testid="interpretation-clarification"
                >
                  <HelpCircle className="w-4 h-4 flex-shrink-0 text-slate-400 mt-1" />
                  <p className="text-sm font-normal text-slate-200 break-words">
                    {result.clarification_question}
                  </p>
                </div>
              )}
          </div>
        ) : !errorMessage ? (
          <div data-testid="interpretation-empty">
            <p className="text-sm font-semibold text-slate-200">
              Ready to Interpret
            </p>
            <p className="text-sm font-normal text-slate-400 mt-1">
              Review your recognized tokens on the left, then select Interpret with AI to generate a guarded English translation.
            </p>
          </div>
        ) : null}
      </div>

      {/* Action Toolbar: Copy & Web Speech TTS */}
      <div
        className="flex flex-wrap items-center justify-between gap-2"
        data-testid="interpretation-toolbar"
      >
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleCopy}
            disabled={!hasResult || !result.interpretation}
            data-testid="copy-translation-btn"
            className="inline-flex items-center gap-1 px-2 py-2 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 disabled:opacity-40 disabled:pointer-events-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          >
            {copied ? (
              <Check className="w-4 h-4 flex-shrink-0 text-emerald-400" />
            ) : (
              <Copy className="w-4 h-4 flex-shrink-0" />
            )}
            <span>{copied ? 'Copied' : 'Copy Translation'}</span>
          </button>

          <button
            type="button"
            onClick={onToggleTts}
            disabled={!canSpeak}
            data-testid="tts-toggle-btn"
            className="inline-flex items-center gap-1 px-2 py-2 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 disabled:opacity-40 disabled:pointer-events-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          >
            {isSpeaking ? (
              <Square className="w-4 h-4 flex-shrink-0" />
            ) : (
              <Volume2 className="w-4 h-4 flex-shrink-0" />
            )}
            <span>{isSpeaking ? 'Stop Audio' : 'Play Audio'}</span>
          </button>
        </div>

        {/* Speech Rate Selector */}
        <div
          className="flex flex-wrap items-center gap-1"
          role="group"
          aria-label="Speech Rate"
          data-testid="tts-rate-group"
        >
          {SPEECH_RATES.map((rateOption) => {
            const isActive = speechRate === rateOption;
            return (
              <button
                key={rateOption}
                type="button"
                onClick={() => onSpeechRateChange(rateOption)}
                disabled={!isTtsSupported}
                aria-pressed={isActive}
                data-testid={`tts-rate-${rateOption}x`}
                className={`px-2 py-1 rounded text-xs font-semibold tabular-nums font-mono disabled:opacity-40 disabled:pointer-events-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                  isActive
                    ? 'bg-indigo-600 text-white'
                    : 'bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700'
                }`}
              >
                {`${rateOption.toFixed(1)}x`}
              </button>
            );
          })}
        </div>
      </div>

      {!isTtsSupported && (
        <p
          className="text-xs font-normal text-slate-400"
          data-testid="tts-unavailable-hint"
        >
          Speech synthesis unavailable in this browser
        </p>
      )}

      {/* Footer Disclaimer */}
      <p
        className="text-xs font-normal text-slate-400 border-t border-slate-800 pt-4"
        data-testid="interpretation-disclaimer"
      >
        AI Interpretation is generated from recognized CV tokens and is not a certified ASL interpreter.
      </p>
    </section>
  );
};
