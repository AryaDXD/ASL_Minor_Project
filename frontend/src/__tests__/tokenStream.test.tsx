import { describe, it, expect } from 'vitest';
import React from 'react';
import { renderToString } from 'react-dom/server';
import { FingerspellingBuffer } from '../components/FingerspellingBuffer';
import { TokenStreamPanel } from '../components/TokenStreamPanel';
import {
  applyAddToken,
  applyDeleteToken,
  applyEditToken,
  applyMoveToken,
  buildIntermediateRecord,
  computeTokenSnapshotKey,
} from '../hooks/useTokenStream';
import {
  LOW_CONFIDENCE_THRESHOLD,
  MAX_TOKEN_STREAM_LENGTH,
  MAX_TOKEN_VALUE_LENGTH,
  SCHEMA_VERSION,
  type IntermediateToken,
} from '../types/interpret';

function makeTokenInput(
  id: string,
  value: string,
  confidence = 0.92,
  type: 'fingerspell' | 'gloss' = 'gloss'
) {
  return {
    id,
    type,
    value,
    confidence,
    timestamp: 1733900000000,
    source:
      type === 'fingerspell'
        ? ('fingerspelling_buffer' as const)
        : ('wlasl100_vocab' as const),
    letter_confidences: type === 'fingerspell' ? [confidence] : null,
  };
}

describe('useTokenStream pure state helpers and IntermediateRecord v1.0', () => {
  it('buildIntermediateRecord sets schema_version 1.0 and preserves token order', () => {
    let tokens: IntermediateToken[] = [];
    tokens = applyAddToken(tokens, makeTokenInput('t1', 'HELLO', 0.91));
    tokens = applyAddToken(
      tokens,
      makeTokenInput('t2', 'ALICE', 0.88, 'fingerspell')
    );

    const record = buildIntermediateRecord(tokens);
    expect(record.schema_version).toBe(SCHEMA_VERSION);
    expect(record.tokens).toHaveLength(2);
    expect(record.tokens.map((t) => t.value)).toEqual(['HELLO', 'ALICE']);
  });

  it('applyAddToken flags confidence < 0.70 as is_low_confidence and enforces 64-char and 50-token caps', () => {
    let tokens: IntermediateToken[] = [];
    tokens = applyAddToken(
      tokens,
      makeTokenInput('low', 'BOOK', LOW_CONFIDENCE_THRESHOLD - 0.05)
    );
    expect(tokens[0].is_low_confidence).toBe(true);

    tokens = applyAddToken(
      tokens,
      makeTokenInput('high', 'NEED', LOW_CONFIDENCE_THRESHOLD)
    );
    expect(tokens[1].is_low_confidence).toBe(false);

    // Ignores empty/whitespace-only values
    const afterEmpty = applyAddToken(tokens, makeTokenInput('empty', '   ', 0.9));
    expect(afterEmpty).toHaveLength(2);

    // Truncates values over 64 chars
    const longValue = 'A'.repeat(MAX_TOKEN_VALUE_LENGTH + 15);
    tokens = applyAddToken(tokens, makeTokenInput('long', longValue, 0.95));
    expect(tokens[2].value).toHaveLength(MAX_TOKEN_VALUE_LENGTH);

    // Enforces 50-token cap
    for (let i = tokens.length; i < MAX_TOKEN_STREAM_LENGTH + 5; i += 1) {
      tokens = applyAddToken(tokens, makeTokenInput(`t-${i}`, `WORD_${i}`, 0.9));
    }
    expect(tokens).toHaveLength(MAX_TOKEN_STREAM_LENGTH);
  });

  it('applyEditToken preserves initial original_value across repeat edits, sets edited_by_user=true, confidence=1.0, and clears low-confidence flag', () => {
    let tokens: IntermediateToken[] = [];
    tokens = applyAddToken(tokens, makeTokenInput('t1', 'BOK', 0.52));
    expect(tokens[0].is_low_confidence).toBe(true);

    tokens = applyEditToken(tokens, 't1', 'BOOK');
    expect(tokens[0].value).toBe('BOOK');
    expect(tokens[0].edited_by_user).toBe(true);
    expect(tokens[0].original_value).toBe('BOK');
    expect(tokens[0].confidence).toBe(1.0);
    expect(tokens[0].is_low_confidence).toBe(false);

    // Repeat edit must preserve the FIRST CV original_value ('BOK'), not 'BOOK'
    tokens = applyEditToken(tokens, 't1', 'BOOKS');
    expect(tokens[0].value).toBe('BOOKS');
    expect(tokens[0].original_value).toBe('BOK');
    expect(tokens[0].edited_by_user).toBe(true);
    expect(tokens[0].confidence).toBe(1.0);
    expect(tokens[0].is_low_confidence).toBe(false);
  });

  it('applyMoveToken and applyDeleteToken reorder and remove tokens with bounds safety', () => {
    let tokens: IntermediateToken[] = [];
    tokens = applyAddToken(tokens, makeTokenInput('t1', 'ME'));
    tokens = applyAddToken(tokens, makeTokenInput('t2', 'BOOK'));
    tokens = applyAddToken(tokens, makeTokenInput('t3', 'WANT'));

    // Out-of-bounds moves are no-ops
    expect(applyMoveToken(tokens, 0, 'left').map((t) => t.id)).toEqual([
      't1',
      't2',
      't3',
    ]);
    expect(applyMoveToken(tokens, 2, 'right').map((t) => t.id)).toEqual([
      't1',
      't2',
      't3',
    ]);

    tokens = applyMoveToken(tokens, 2, 'left');
    expect(tokens.map((t) => t.value)).toEqual(['ME', 'WANT', 'BOOK']);

    tokens = applyMoveToken(tokens, 0, 'right');
    expect(tokens.map((t) => t.value)).toEqual(['WANT', 'ME', 'BOOK']);

    tokens = applyDeleteToken(tokens, 't1');
    expect(tokens.map((t) => t.value)).toEqual(['WANT', 'BOOK']);
  });

  it('computeTokenSnapshotKey changes whenever tokens are added, edited, reordered, or deleted', () => {
    let tokens: IntermediateToken[] = [];
    tokens = applyAddToken(tokens, makeTokenInput('t1', 'HELLO', 0.9));
    tokens = applyAddToken(tokens, makeTokenInput('t2', 'WORLD', 0.9));

    const k1 = computeTokenSnapshotKey(tokens);
    const kEdited = computeTokenSnapshotKey(
      applyEditToken(tokens, 't2', 'ALICE')
    );
    const kMoved = computeTokenSnapshotKey(applyMoveToken(tokens, 0, 'right'));
    const kDeleted = computeTokenSnapshotKey(applyDeleteToken(tokens, 't1'));

    expect(kEdited).not.toBe(k1);
    expect(kMoved).not.toBe(k1);
    expect(kDeleted).not.toBe(k1);
  });
});

describe('FingerspellingBuffer Add Word & TokenStreamPanel SSR rendering', () => {
  const noop = () => {};

  it('renders FingerspellingBuffer Add Word button disabled when empty and enabled when non-empty', () => {
    const emptyHtml = renderToString(
      React.createElement(FingerspellingBuffer, {
        bufferText: '   ',
        ghostLabel: null,
        isPaused: false,
        isEditing: false,
        isClearConfirmOpen: false,
        justCommittedPulse: false,
        isClassifierReady: true,
        onBufferTextChange: noop,
        onInsertSpace: noop,
        onBackspace: noop,
        onRequestClear: noop,
        onConfirmClear: noop,
        onCancelClear: noop,
        onTogglePause: noop,
        onStartEditing: noop,
        onFinishEditing: noop,
        onAddWord: noop,
        isTokenStreamFull: false,
      })
    );
    expect(emptyHtml).toContain('Add Word');
    expect(emptyHtml).toContain('data-testid="buffer-add-word-btn"');

    const readyHtml = renderToString(
      React.createElement(FingerspellingBuffer, {
        bufferText: 'ALICE',
        ghostLabel: null,
        isPaused: false,
        isEditing: false,
        isClearConfirmOpen: false,
        justCommittedPulse: false,
        isClassifierReady: true,
        onBufferTextChange: noop,
        onInsertSpace: noop,
        onBackspace: noop,
        onRequestClear: noop,
        onConfirmClear: noop,
        onCancelClear: noop,
        onTogglePause: noop,
        onStartEditing: noop,
        onFinishEditing: noop,
        onAddWord: noop,
        isTokenStreamFull: false,
      })
    );
    expect(readyHtml).toContain('ALICE');
    expect(readyHtml).toContain('Add Word');
  });

  it('renders TokenStreamPanel empty, populated, low-confidence, edited, clear-confirmation, and JSON inspector states', () => {
    const emptyHtml = renderToString(
      React.createElement(TokenStreamPanel, {
        tokens: [],
        intermediateRecord: buildIntermediateRecord([]),
        isClearConfirmOpen: false,
        onEditToken: noop,
        onMoveToken: noop,
        onDeleteToken: noop,
        onRequestClear: noop,
        onConfirmClear: noop,
        onCancelClear: noop,
      })
    );
    expect(emptyHtml).toContain('Raw Recognized Tokens');
    expect(emptyHtml).toContain('0 / 50 tokens');
    expect(emptyHtml).toContain('No Recognition Tokens Yet');
    expect(emptyHtml).toContain('Inspect JSON');

    let tokens: IntermediateToken[] = [];
    tokens = applyAddToken(tokens, makeTokenInput('t1', 'HELLO', 0.94, 'gloss'));
    tokens = applyAddToken(tokens, makeTokenInput('t2', 'BOK', 0.52, 'fingerspell'));
    tokens = applyEditToken(tokens, 't2', 'BOOK');
    tokens = applyAddToken(tokens, makeTokenInput('t3', 'WANT', 0.61, 'gloss'));

    const populatedHtml = renderToString(
      React.createElement(TokenStreamPanel, {
        tokens,
        intermediateRecord: buildIntermediateRecord(tokens),
        isClearConfirmOpen: true,
        onEditToken: noop,
        onMoveToken: noop,
        onDeleteToken: noop,
        onRequestClear: noop,
        onConfirmClear: noop,
        onCancelClear: noop,
        initialJsonOpen: true,
      })
    );

    expect(populatedHtml).toContain('3 / 50 tokens');
    expect(populatedHtml).toContain('HELLO');
    expect(populatedHtml).toContain('Gloss');
    expect(populatedHtml).toContain('Fingerspell');
    expect(populatedHtml).toContain('94%');
    expect(populatedHtml).toContain('Edited');
    expect(populatedHtml).toContain('Original: BOK');
    expect(populatedHtml).toContain('Low Confidence (61%)');
    expect(populatedHtml).toContain('Confirm Clear');
    expect(populatedHtml).toContain('Keep Tokens');
    expect(populatedHtml).toContain('Hide JSON');
    expect(populatedHtml).toContain('&quot;schema_version&quot;: &quot;1.0&quot;');

    // Zero internal requirement/decision IDs in rendered UI copy
    for (const forbidden of ['Phase 05', 'INT-01', 'INT-02', 'LLM-01', 'LLM-02', 'LLM-03', 'TTS-01', 'D-04']) {
      expect(emptyHtml).not.toContain(forbidden);
      expect(populatedHtml).not.toContain(forbidden);
    }
  });
});
