import React, { useEffect, useRef } from 'react';
import {
  Check,
  Delete,
  Pause,
  Pencil,
  Play,
  Plus,
  Space,
  Trash2,
} from 'lucide-react';

export interface FingerspellingBufferProps {
  bufferText: string;
  ghostLabel: string | null;
  isPaused: boolean;
  isEditing: boolean;
  isClearConfirmOpen: boolean;
  justCommittedPulse: boolean;
  isClassifierReady: boolean;
  onBufferTextChange: (nextText: string) => void;
  onInsertSpace: () => void;
  onBackspace: () => void;
  onRequestClear: () => void;
  onConfirmClear: () => void;
  onCancelClear: () => void;
  onTogglePause: () => void;
  onStartEditing: () => void;
  onFinishEditing: () => void;
  onAddWord?: () => void;
  isTokenStreamFull?: boolean;
  className?: string;
}

/**
 * Prevents double-toggling when clicking the "Finish Buffer Edit" button blurs
 * the inline textarea before the button's onClick handler executes.
 */
export function shouldExitEditOnBlur(
  relatedTarget: EventTarget | null,
  editToggleButton: EventTarget | null
): boolean {
  return relatedTarget !== editToggleButton;
}

export const FingerspellingBuffer: React.FC<FingerspellingBufferProps> = ({
  bufferText,
  ghostLabel,
  isPaused,
  isEditing,
  isClearConfirmOpen,
  justCommittedPulse,
  isClassifierReady,
  onBufferTextChange,
  onInsertSpace,
  onBackspace,
  onRequestClear,
  onConfirmClear,
  onCancelClear,
  onTogglePause,
  onStartEditing,
  onFinishEditing,
  onAddWord,
  isTokenStreamFull = false,
  className = '',
}) => {
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const editToggleBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (isEditing && textareaRef.current) {
      textareaRef.current.focus();
    }
  }, [isEditing]);

  const charCount = bufferText.length;
  const charCountLabel =
    charCount === 1 ? '1 character' : `${charCount} characters`;

  const activeGhost = !isPaused && ghostLabel !== null ? ghostLabel : null;
  const showEmptyState = !isEditing && charCount === 0 && activeGhost === null;

  const leadingText =
    justCommittedPulse && charCount > 0 ? bufferText.slice(0, -1) : bufferText;
  const trailingChar =
    justCommittedPulse && charCount > 0 ? bufferText.slice(-1) : null;

  const editToggleLabel = isEditing ? 'Finish Buffer Edit' : 'Edit Buffer Text';
  const pauseLabel = isPaused ? 'Resume Capture' : 'Pause Capture';

  return (
    <div
      className={`bg-slate-900 rounded-xl border border-slate-800 p-4 shadow-xl flex flex-col space-y-4 ${className}`}
      data-testid="fingerspelling-buffer-card"
      data-classifier-ready={isClassifierReady ? 'true' : 'false'}
      role="region"
      aria-label="Fingerspelling Buffer"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
        <div className="flex flex-wrap items-center gap-2">
          <h3 className="text-sm font-semibold text-slate-200">
            Fingerspelling Buffer
          </h3>
          <span
            className="tabular-nums font-mono text-xs font-semibold text-slate-400 bg-slate-950 border border-slate-800 rounded px-2 py-1"
            aria-live="polite"
            data-testid="buffer-char-count"
          >
            {charCountLabel}
          </span>
          {isPaused && (
            <span
              className="bg-amber-950/80 border border-amber-700 text-amber-400 px-2 py-1 rounded text-xs font-semibold"
              data-testid="buffer-paused-badge"
            >
              Capture Paused — Live Recognition Active
            </span>
          )}
        </div>

        <button
          ref={editToggleBtnRef}
          type="button"
          onClick={isEditing ? onFinishEditing : onStartEditing}
          aria-label={editToggleLabel}
          title={editToggleLabel}
          data-testid="buffer-edit-toggle"
          className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
        >
          {isEditing ? (
            <Check className="w-4 h-4 flex-shrink-0" />
          ) : (
            <Pencil className="w-4 h-4 flex-shrink-0" />
          )}
          <span>{editToggleLabel}</span>
        </button>
      </div>

      {/* Scrollable Stage Well */}
      <div
        className={`bg-slate-950 rounded-lg border border-slate-800 p-4 min-h-28 max-h-40 overflow-y-auto break-words whitespace-pre-wrap ${
          !isEditing ? 'cursor-text' : ''
        }`}
        aria-live="polite"
        data-testid="fingerspelling-buffer-well"
        onClick={!isEditing ? onStartEditing : undefined}
      >
        {isEditing ? (
          <textarea
            ref={textareaRef}
            value={bufferText}
            onChange={(e) => onBufferTextChange(e.target.value)}
            onBlur={(e) => {
              if (
                shouldExitEditOnBlur(e.relatedTarget, editToggleBtnRef.current)
              ) {
                onFinishEditing();
              }
            }}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                e.preventDefault();
                onFinishEditing();
              }
            }}
            rows={3}
            aria-label="Edit fingerspelling buffer text"
            data-testid="fingerspelling-edit-textarea"
            className="text-xl font-semibold font-mono text-slate-100 bg-transparent w-full resize-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 rounded"
          />
        ) : showEmptyState ? (
          <div data-testid="fingerspelling-buffer-empty">
            <p className="text-sm font-semibold text-slate-200">
              Buffer Ready for Spelling
            </p>
            <p className="text-sm font-normal text-slate-400 mt-1">
              Hold any static letter (~375ms) or trace J or Z to append characters into the text buffer.
            </p>
          </div>
        ) : (
          <div
            className="text-xl font-semibold font-mono text-slate-100"
            data-testid="fingerspelling-buffer-text"
          >
            {/* T-03-07 mitigation: bind bufferText and ghostLabel strictly as JSX text nodes */}
            {leadingText}
            {trailingChar !== null && (
              <span
                className="bg-emerald-950/80 text-emerald-300 ring-1 ring-emerald-500 rounded px-1 motion-reduce:transition-none"
                data-testid="buffer-commit-pulse"
              >
                {trailingChar}
              </span>
            )}
            {activeGhost !== null && (
              <span
                className="text-slate-400 border-b-2 border-dashed border-slate-500 ml-1"
                data-testid="buffer-ghost-preview"
              >
                {activeGhost}
              </span>
            )}
            <span
              aria-hidden="true"
              className="inline-block w-1 h-6 bg-indigo-600 align-middle ml-1"
              data-testid="buffer-active-caret"
            />
          </div>
        )}
      </div>

      {/* Inline Non-Blocking Destructive Confirmation */}
      {isClearConfirmOpen && (
        <div
          className="bg-slate-950 border border-rose-600/80 rounded-lg p-4 space-y-2 text-xs font-semibold"
          data-testid="clear-confirm-banner"
          role="alertdialog"
          aria-label="Confirm Clear Buffer"
        >
          <p className="text-slate-200">
            {`Clear Buffer: Erase all ${charCountLabel} from the fingerspelling buffer?`}
          </p>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={onConfirmClear}
              data-testid="confirm-clear-btn"
              className="px-4 py-2 rounded text-xs font-semibold bg-rose-600 hover:bg-rose-500 text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            >
              Confirm Clear
            </button>
            <button
              type="button"
              onClick={onCancelClear}
              data-testid="cancel-clear-btn"
              className="px-4 py-2 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            >
              Keep Text
            </button>
          </div>
        </div>
      )}

      {/* Explicit Buffer Action Bar */}
      <div
        className="flex flex-wrap gap-2"
        data-testid="buffer-action-bar"
        role="toolbar"
        aria-label="Buffer Editing Controls"
      >
        <button
          type="button"
          onClick={onInsertSpace}
          aria-label="Insert Space"
          title="Insert Space"
          data-testid="buffer-space-btn"
          className="inline-flex items-center px-2 py-2 gap-1 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
        >
          <Space className="w-4 h-4 flex-shrink-0" />
          <span>Space</span>
        </button>

        <button
          type="button"
          onClick={onBackspace}
          disabled={charCount === 0}
          aria-label="Backspace Character"
          title="Backspace Character"
          data-testid="buffer-backspace-btn"
          className="inline-flex items-center px-2 py-2 gap-1 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 disabled:opacity-40 disabled:pointer-events-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
        >
          <Delete className="w-4 h-4 flex-shrink-0" />
          <span>Backspace</span>
        </button>

        <button
          type="button"
          onClick={onRequestClear}
          disabled={charCount === 0}
          aria-label="Clear Buffer"
          title="Clear Buffer"
          data-testid="buffer-clear-btn"
          className="inline-flex items-center px-2 py-2 gap-1 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 disabled:opacity-40 disabled:pointer-events-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
        >
          <Trash2 className="w-4 h-4 flex-shrink-0" />
          <span>Clear Buffer</span>
        </button>

        <button
          type="button"
          onClick={onTogglePause}
          aria-label={pauseLabel}
          title={pauseLabel}
          aria-pressed={isPaused}
          data-testid="buffer-pause-btn"
          className={`inline-flex items-center px-2 py-2 gap-1 rounded text-xs font-semibold border focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
            isPaused
              ? 'bg-amber-950/80 border-amber-700 text-amber-400 hover:bg-amber-900/80'
              : 'bg-slate-800 hover:bg-slate-700 text-slate-200 border-slate-700'
          }`}
        >
          {isPaused ? (
            <Play className="w-4 h-4 flex-shrink-0" />
          ) : (
            <Pause className="w-4 h-4 flex-shrink-0" />
          )}
          <span>{pauseLabel}</span>
        </button>

        {onAddWord && (
          <button
            type="button"
            onClick={onAddWord}
            disabled={bufferText.trim().length === 0 || Boolean(isTokenStreamFull)}
            aria-label="Add Word"
            title="Add Word"
            data-testid="buffer-add-word-btn"
            className="inline-flex items-center px-4 py-2 gap-1 rounded text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white disabled:opacity-40 disabled:pointer-events-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          >
            <Plus className="w-4 h-4 flex-shrink-0" />
            <span>Add Word</span>
          </button>
        )}
      </div>
    </div>
  );
};
