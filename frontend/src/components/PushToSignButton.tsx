import React, { useRef } from 'react';
import { Hand, Loader2 } from 'lucide-react';
import { MAX_CLIP_FRAMES } from '../types/inference';
import type { PushToSignStatus } from '../hooks/usePushToSign';

export interface PushToSignButtonProps {
  status: PushToSignStatus;
  frameCount: number;
  disabled: boolean;
  onStartRecording: () => void;
  onStopAndClassify: () => void;
  onCancelRecording: () => void;
  className?: string;
}

const ASSUMED_FPS = 30;

export const PushToSignButton: React.FC<PushToSignButtonProps> = ({
  status,
  frameCount,
  disabled,
  onStartRecording,
  onStopAndClassify,
  onCancelRecording,
  className = '',
}) => {
  const isRecording = status === 'recording';
  const isEvaluating = status === 'evaluating';
  const pointerHeldRef = useRef(false);
  const clampedFrames = Math.min(MAX_CLIP_FRAMES, Math.max(0, frameCount));
  const durationSeconds = (clampedFrames / ASSUMED_FPS).toFixed(1);
  const progressPct = Math.min(
    100,
    Math.max(0, Math.round((clampedFrames / MAX_CLIP_FRAMES) * 100))
  );

  const buttonLabel = disabled
    ? 'Start Camera to Sign'
    : isRecording
      ? 'Recording Sign… Release to Classify'
      : isEvaluating
        ? 'Classifying Clip…'
        : 'Hold to Sign (Space)';

  const buttonTheme = disabled
    ? 'bg-slate-800 text-slate-400 border-slate-700 cursor-not-allowed'
    : isRecording
      ? 'bg-rose-600 text-white border-rose-500'
      : isEvaluating
        ? 'bg-slate-800 text-slate-200 border-slate-700 cursor-wait'
        : 'bg-indigo-600 hover:bg-indigo-500 text-white border-indigo-500';

  return (
    <div
      className={`bg-slate-900 rounded-xl border border-slate-800 p-4 flex flex-col space-y-2 ${className}`}
      data-testid="push-to-sign-container"
    >
      <button
        type="button"
        disabled={disabled || isEvaluating}
        aria-pressed={isRecording}
        aria-label="Hold to Sign"
        title="Hold to Sign"
        data-testid="push-to-sign-button"
        onPointerDown={(e) => {
          if (disabled || isEvaluating) return;
          if (e.button !== 0 && e.pointerType === 'mouse') return;
          pointerHeldRef.current = true;
          onStartRecording();
        }}
        onPointerUp={() => {
          if (pointerHeldRef.current) {
            pointerHeldRef.current = false;
            if (isRecording) {
              onStopAndClassify();
            }
          }
        }}
        onPointerCancel={() => {
          if (pointerHeldRef.current) {
            pointerHeldRef.current = false;
            if (isRecording) {
              onCancelRecording();
            }
          }
        }}
        onPointerLeave={() => {
          if (pointerHeldRef.current) {
            pointerHeldRef.current = false;
            if (isRecording) {
              onCancelRecording();
            }
          }
        }}
        className={`w-full min-h-12 px-4 py-2 rounded-lg border text-sm font-semibold flex items-center justify-center gap-2 transition select-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${buttonTheme}`}
      >
        {isRecording ? (
          <span
            className="w-2 h-2 rounded-full bg-white motion-safe:animate-pulse flex-shrink-0"
            aria-hidden="true"
          />
        ) : isEvaluating ? (
          <Loader2 className="w-4 h-4 animate-spin flex-shrink-0" />
        ) : (
          <Hand className="w-4 h-4 flex-shrink-0" />
        )}
        <span>{buttonLabel}</span>
      </button>

      <div className="flex items-center justify-between gap-2 text-xs font-semibold text-slate-400">
        <span>Clip Buffer</span>
        <span
          className="font-mono text-xs font-semibold tabular-nums whitespace-nowrap text-slate-300"
          data-testid="clip-frame-counter"
        >
          {`${clampedFrames} / ${MAX_CLIP_FRAMES} frames • ${durationSeconds}s`}
        </span>
      </div>

      <div
        className="w-full bg-slate-800 rounded-full h-2 overflow-hidden"
        role="progressbar"
        aria-label="Clip Recording Duration"
        aria-valuemin={0}
        aria-valuemax={MAX_CLIP_FRAMES}
        aria-valuenow={clampedFrames}
        data-testid="clip-duration-bar-container"
      >
        <div
          className={`h-full transition-all duration-75 ${
            isRecording ? 'bg-rose-600' : 'bg-slate-600'
          } ${clampedFrames === 0 ? 'w-0 opacity-0' : 'opacity-100'}`}
          style={{ width: `${progressPct}%` }}
          data-testid="clip-duration-bar-fill"
        />
      </div>
    </div>
  );
};
