import React, { useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Check,
  Code,
  Pencil,
  Trash2,
  X,
} from 'lucide-react';
import {
  LOW_CONFIDENCE_THRESHOLD,
  MAX_TOKEN_STREAM_LENGTH,
  MAX_TOKEN_VALUE_LENGTH,
  type IntermediateRecord,
  type IntermediateToken,
} from '../types/interpret';

export interface TokenStreamPanelProps {
  tokens: IntermediateToken[];
  intermediateRecord: IntermediateRecord;
  isClearConfirmOpen: boolean;
  onEditToken: (id: string, nextValue: string) => void;
  onMoveToken: (index: number, direction: 'left' | 'right') => void;
  onDeleteToken: (id: string) => void;
  onRequestClear: () => void;
  onConfirmClear: () => void;
  onCancelClear: () => void;
  initialJsonOpen?: boolean;
  className?: string;
}

function formatTokenTimestamp(timestamp: number): string {
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) {
    return '--:--:--';
  }
  return date.toISOString().slice(11, 19);
}

function formatConfidencePercent(confidence: number): string {
  const clamped = Math.min(1, Math.max(0, Number.isFinite(confidence) ? confidence : 0));
  return `${Math.round(clamped * 100)}%`;
}

export const TokenStreamPanel: React.FC<TokenStreamPanelProps> = ({
  tokens,
  intermediateRecord,
  isClearConfirmOpen,
  onEditToken,
  onMoveToken,
  onDeleteToken,
  onRequestClear,
  onConfirmClear,
  onCancelClear,
  initialJsonOpen = false,
  className = '',
}) => {
  const [isJsonOpen, setIsJsonOpen] = useState<boolean>(initialJsonOpen);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftValue, setDraftValue] = useState<string>('');

  const startEditing = (token: IntermediateToken) => {
    setEditingId(token.id);
    setDraftValue(token.value);
  };

  const cancelEditing = () => {
    setEditingId(null);
    setDraftValue('');
  };

  const saveEditing = (id: string) => {
    const trimmed = draftValue.trim();
    if (trimmed.length > 0) {
      onEditToken(id, trimmed);
    }
    setEditingId(null);
    setDraftValue('');
  };

  const tokenCountLabel =
    tokens.length === 1
      ? '1 recognized token'
      : `${tokens.length} recognized tokens`;

  return (
    <section
      className={`bg-slate-900 rounded-xl border border-slate-800 p-4 shadow-xl flex flex-col space-y-4 overflow-hidden ${className}`}
      data-testid="token-stream-panel"
      aria-label="Raw Recognized Tokens"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-4">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-xl font-semibold text-slate-100">
            Raw Recognized Tokens
          </h2>
          <span
            className="tabular-nums font-mono text-xs font-semibold text-slate-400 bg-slate-950 border border-slate-800 rounded px-2 py-1"
            data-testid="token-stream-count"
          >
            {`${tokens.length} / ${MAX_TOKEN_STREAM_LENGTH} tokens`}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setIsJsonOpen((prev) => !prev)}
            aria-expanded={isJsonOpen}
            data-testid="toggle-json-inspector-btn"
            className="inline-flex items-center gap-1 px-2 py-2 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          >
            <Code className="w-4 h-4 flex-shrink-0" />
            <span>{isJsonOpen ? 'Hide JSON' : 'Inspect JSON'}</span>
          </button>

          <button
            type="button"
            onClick={onRequestClear}
            disabled={tokens.length === 0}
            data-testid="clear-tokens-btn"
            className="inline-flex items-center gap-1 px-2 py-2 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 disabled:opacity-40 disabled:pointer-events-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          >
            <Trash2 className="w-4 h-4 flex-shrink-0" />
            <span>Clear Tokens</span>
          </button>
        </div>
      </div>

      {/* Inline Non-Blocking Clear Confirmation */}
      {isClearConfirmOpen && (
        <div
          className="bg-slate-950 border border-rose-600/80 rounded-lg p-4 space-y-2 text-xs font-semibold"
          data-testid="clear-tokens-confirm-banner"
          role="alertdialog"
          aria-label="Confirm Clear Tokens"
        >
          <p className="text-slate-200">
            {`Clear Tokens: Remove all ${tokenCountLabel} from the sequence?`}
          </p>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={onConfirmClear}
              data-testid="confirm-clear-tokens-btn"
              className="px-4 py-2 rounded text-xs font-semibold bg-rose-600 hover:bg-rose-500 text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            >
              Confirm Clear
            </button>
            <button
              type="button"
              onClick={onCancelClear}
              data-testid="cancel-clear-tokens-btn"
              className="px-4 py-2 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            >
              Keep Tokens
            </button>
          </div>
        </div>
      )}

      {/* Token List or Empty State */}
      {tokens.length === 0 ? (
        <div
          className="bg-slate-950 rounded-xl border border-slate-800 p-4"
          data-testid="token-stream-empty"
        >
          <p className="text-sm font-semibold text-slate-200">
            No Recognition Tokens Yet
          </p>
          <p className="text-sm font-normal text-slate-400 mt-1">
            Add a fingerspelled word using Add Word or perform a WLASL100 sign in Vocabulary mode to build a token sequence.
          </p>
        </div>
      ) : (
        <ol
          className="max-h-80 overflow-y-auto space-y-2"
          data-testid="token-stream-list"
        >
          {tokens.map((token, index) => {
            const isEditing = editingId === token.id;
            const isLowConfidence =
              !token.edited_by_user &&
              (token.is_low_confidence ||
                token.confidence < LOW_CONFIDENCE_THRESHOLD);
            const pct = formatConfidencePercent(token.confidence);

            return (
              <li
                key={token.id}
                data-testid={`token-row-${token.id}`}
                className="bg-slate-950 rounded-lg border border-slate-800 p-4 flex flex-col space-y-2"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2 min-w-0">
                    <span className="tabular-nums font-mono text-xs font-semibold text-slate-400">
                      {`${index + 1}.`}
                    </span>

                    <span className="px-2 py-1 rounded text-xs font-semibold bg-slate-800 border border-slate-700 text-slate-300">
                      {token.type === 'fingerspell' ? 'Fingerspell' : 'Gloss'}
                    </span>

                    {!isEditing && (
                      <span
                        className="font-mono text-sm font-semibold text-slate-100 break-words"
                        data-testid={`token-value-${token.id}`}
                      >
                        {token.value}
                      </span>
                    )}

                    {token.edited_by_user ? (
                      <span
                        className="px-2 py-1 rounded text-xs font-semibold bg-cyan-950/80 border border-cyan-700 text-cyan-400"
                        data-testid={`token-badge-edited-${token.id}`}
                      >
                        Edited
                      </span>
                    ) : isLowConfidence ? (
                      <span
                        className="px-2 py-1 rounded text-xs font-semibold tabular-nums font-mono bg-amber-950/80 border border-amber-700 text-amber-400"
                        data-testid={`token-badge-low-${token.id}`}
                      >
                        {`Low Confidence (${pct})`}
                      </span>
                    ) : (
                      <span
                        className="px-2 py-1 rounded text-xs font-semibold tabular-nums font-mono bg-emerald-950/80 border border-emerald-800 text-emerald-400"
                        data-testid={`token-badge-high-${token.id}`}
                      >
                        {pct}
                      </span>
                    )}

                    <span className="tabular-nums font-mono text-xs font-normal text-slate-400">
                      {formatTokenTimestamp(token.timestamp)}
                    </span>
                  </div>

                  {/* Row Actions */}
                  <div className="flex flex-wrap items-center gap-1">
                    <button
                      type="button"
                      onClick={() => onMoveToken(index, 'left')}
                      disabled={index === 0}
                      aria-label="Move Left"
                      title="Move Left"
                      data-testid={`token-move-left-${token.id}`}
                      className="p-2 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 disabled:opacity-40 disabled:pointer-events-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                    >
                      <ArrowLeft className="w-4 h-4 flex-shrink-0" />
                    </button>

                    <button
                      type="button"
                      onClick={() => onMoveToken(index, 'right')}
                      disabled={index === tokens.length - 1}
                      aria-label="Move Right"
                      title="Move Right"
                      data-testid={`token-move-right-${token.id}`}
                      className="p-2 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 disabled:opacity-40 disabled:pointer-events-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                    >
                      <ArrowRight className="w-4 h-4 flex-shrink-0" />
                    </button>

                    <button
                      type="button"
                      onClick={() =>
                        isEditing ? cancelEditing() : startEditing(token)
                      }
                      aria-label="Edit Token"
                      title="Edit Token"
                      data-testid={`token-edit-${token.id}`}
                      className="p-2 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                    >
                      <Pencil className="w-4 h-4 flex-shrink-0" />
                    </button>

                    <button
                      type="button"
                      onClick={() => onDeleteToken(token.id)}
                      aria-label="Delete Token"
                      title="Delete Token"
                      data-testid={`token-delete-${token.id}`}
                      className="p-2 rounded text-xs font-semibold bg-slate-800 hover:bg-rose-950 text-slate-200 hover:text-rose-400 border border-slate-700 hover:border-rose-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                    >
                      <Trash2 className="w-4 h-4 flex-shrink-0" />
                    </button>
                  </div>
                </div>

                {/* Inline Edit Input */}
                {isEditing && (
                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    <input
                      type="text"
                      value={draftValue}
                      maxLength={MAX_TOKEN_VALUE_LENGTH}
                      onChange={(e) => setDraftValue(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          e.preventDefault();
                          saveEditing(token.id);
                        } else if (e.key === 'Escape') {
                          e.preventDefault();
                          cancelEditing();
                        }
                      }}
                      aria-label="Edit token value"
                      data-testid={`token-edit-input-${token.id}`}
                      className="flex-1 min-w-0 bg-slate-900 border border-slate-700 rounded px-2 py-2 font-mono text-sm font-normal text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                    />
                    <button
                      type="button"
                      onClick={() => saveEditing(token.id)}
                      disabled={draftValue.trim().length === 0}
                      data-testid={`token-save-${token.id}`}
                      className="inline-flex items-center gap-1 px-2 py-2 rounded text-xs font-semibold bg-emerald-700 hover:bg-emerald-600 text-white disabled:opacity-40 disabled:pointer-events-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                    >
                      <Check className="w-4 h-4 flex-shrink-0" />
                      <span>Save</span>
                    </button>
                    <button
                      type="button"
                      onClick={cancelEditing}
                      data-testid={`token-cancel-${token.id}`}
                      className="inline-flex items-center gap-1 px-2 py-2 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                    >
                      <X className="w-4 h-4 flex-shrink-0" />
                      <span>Cancel</span>
                    </button>
                  </div>
                )}

                {/* Preserved Original Value on User-Edited Tokens */}
                {token.edited_by_user && token.original_value !== null && (
                  <p
                    className="text-xs font-normal font-mono text-slate-400 break-words"
                    data-testid={`token-original-${token.id}`}
                  >
                    {`Original: ${token.original_value}`}
                  </p>
                )}
              </li>
            );
          })}
        </ol>
      )}

      {/* Collapsible Raw JSON Inspector */}
      {isJsonOpen && (
        <pre
          className="bg-slate-950 border border-slate-800 rounded-lg p-4 max-h-64 overflow-y-auto overflow-x-auto font-mono text-xs font-normal text-slate-300"
          data-testid="token-json-inspector"
        >
          {JSON.stringify(intermediateRecord, null, 2)}
        </pre>
      )}
    </section>
  );
};
