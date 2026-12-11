import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  LOW_CONFIDENCE_THRESHOLD,
  MAX_TOKEN_STREAM_LENGTH,
  MAX_TOKEN_VALUE_LENGTH,
  SCHEMA_VERSION,
  type IntermediateRecord,
  type IntermediateToken,
  type TokenSource,
  type TokenType,
} from '../types/interpret';

export interface AddTokenInput {
  id: string;
  type: TokenType;
  value: string;
  confidence: number;
  timestamp: number;
  source: TokenSource;
  letter_confidences?: number[] | null;
}

function clampConfidence(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

function sanitizeTokenValue(value: string): string {
  return value.trim().slice(0, MAX_TOKEN_VALUE_LENGTH);
}

export function buildIntermediateRecord(
  tokens: IntermediateToken[]
): IntermediateRecord {
  return {
    schema_version: SCHEMA_VERSION,
    tokens: tokens.slice(0, MAX_TOKEN_STREAM_LENGTH),
  };
}

export function computeTokenSnapshotKey(tokens: IntermediateToken[]): string {
  return tokens
    .map(
      (token) =>
        `${token.id}:${token.type}:${token.value}:${token.edited_by_user ? '1' : '0'}`
    )
    .join('|');
}

export function applyAddToken(
  tokens: IntermediateToken[],
  input: AddTokenInput
): IntermediateToken[] {
  if (tokens.length >= MAX_TOKEN_STREAM_LENGTH) {
    return tokens;
  }
  const sanitizedValue = sanitizeTokenValue(input.value);
  if (sanitizedValue.length === 0) {
    return tokens;
  }

  const confidence = clampConfidence(input.confidence);
  const letterConfidences =
    input.letter_confidences && input.letter_confidences.length > 0
      ? input.letter_confidences.map(clampConfidence)
      : null;

  const nextToken: IntermediateToken = {
    id: input.id,
    type: input.type,
    value: sanitizedValue,
    confidence,
    timestamp: Math.max(0, Math.floor(input.timestamp)),
    source: input.source,
    edited_by_user: false,
    original_value: null,
    letter_confidences: letterConfidences,
    is_low_confidence: confidence < LOW_CONFIDENCE_THRESHOLD,
  };

  return [...tokens, nextToken];
}

export function applyEditToken(
  tokens: IntermediateToken[],
  id: string,
  nextValue: string
): IntermediateToken[] {
  const sanitizedValue = sanitizeTokenValue(nextValue);
  if (sanitizedValue.length === 0) {
    return tokens;
  }

  return tokens.map((token) => {
    if (token.id !== id) {
      return token;
    }
    return {
      ...token,
      value: sanitizedValue,
      edited_by_user: true,
      original_value: token.original_value ?? token.value,
      confidence: 1.0,
      is_low_confidence: false,
    };
  });
}

export function applyMoveToken(
  tokens: IntermediateToken[],
  index: number,
  direction: 'left' | 'right'
): IntermediateToken[] {
  if (index < 0 || index >= tokens.length) {
    return tokens;
  }
  const targetIndex = direction === 'left' ? index - 1 : index + 1;
  if (targetIndex < 0 || targetIndex >= tokens.length) {
    return tokens;
  }
  const next = [...tokens];
  const current = next[index];
  next[index] = next[targetIndex];
  next[targetIndex] = current;
  return next;
}

export function applyDeleteToken(
  tokens: IntermediateToken[],
  id: string
): IntermediateToken[] {
  const filtered = tokens.filter((token) => token.id !== id);
  return filtered.length === tokens.length ? tokens : filtered;
}

export interface UseTokenStreamReturn {
  tokens: IntermediateToken[];
  intermediateRecord: IntermediateRecord;
  snapshotKey: string;
  isFull: boolean;
  isClearConfirmOpen: boolean;
  addFingerspelledWord: (
    value: string,
    letterConfidences?: number[] | null
  ) => void;
  appendVocabGloss: (gloss: string, confidence: number) => void;
  editToken: (id: string, nextValue: string) => void;
  moveToken: (index: number, direction: 'left' | 'right') => void;
  deleteToken: (id: string) => void;
  requestClear: () => void;
  confirmClear: () => void;
  cancelClear: () => void;
}

export function useTokenStream(): UseTokenStreamReturn {
  const [tokens, setTokens] = useState<IntermediateToken[]>([]);
  const [isClearConfirmOpen, setIsClearConfirmOpen] = useState<boolean>(false);
  const nextIdCounterRef = useRef<number>(1);

  const createTokenId = useCallback((prefix: string) => {
    const id = `${prefix}-${Date.now()}-${nextIdCounterRef.current}`;
    nextIdCounterRef.current += 1;
    return id;
  }, []);

  const addFingerspelledWord = useCallback(
    (value: string, letterConfidences?: number[] | null) => {
      const validConfidences =
        letterConfidences && letterConfidences.length > 0
          ? letterConfidences.map(clampConfidence)
          : null;
      const meanConfidence = validConfidences
        ? validConfidences.reduce((sum, score) => sum + score, 0) /
          validConfidences.length
        : 1.0;

      setTokens((prev) =>
        applyAddToken(prev, {
          id: createTokenId('fs'),
          type: 'fingerspell',
          value,
          confidence: meanConfidence,
          timestamp: Date.now(),
          source: 'fingerspelling_buffer',
          letter_confidences: validConfidences,
        })
      );
    },
    [createTokenId]
  );

  const appendVocabGloss = useCallback(
    (gloss: string, confidence: number) => {
      setTokens((prev) =>
        applyAddToken(prev, {
          id: createTokenId('gl'),
          type: 'gloss',
          value: gloss,
          confidence,
          timestamp: Date.now(),
          source: 'wlasl100_vocab',
          letter_confidences: null,
        })
      );
    },
    [createTokenId]
  );

  const editToken = useCallback((id: string, nextValue: string) => {
    setTokens((prev) => applyEditToken(prev, id, nextValue));
  }, []);

  const moveToken = useCallback(
    (index: number, direction: 'left' | 'right') => {
      setTokens((prev) => applyMoveToken(prev, index, direction));
    },
    []
  );

  const deleteToken = useCallback((id: string) => {
    setTokens((prev) => applyDeleteToken(prev, id));
  }, []);

  const requestClear = useCallback(() => {
    if (tokens.length > 0) {
      setIsClearConfirmOpen(true);
    }
  }, [tokens.length]);

  useEffect(() => {
    if (tokens.length === 0) {
      setIsClearConfirmOpen(false);
    }
  }, [tokens.length]);

  const confirmClear = useCallback(() => {
    setTokens([]);
    setIsClearConfirmOpen(false);
  }, []);

  const cancelClear = useCallback(() => {
    setIsClearConfirmOpen(false);
  }, []);

  const intermediateRecord = useMemo(
    () => buildIntermediateRecord(tokens),
    [tokens]
  );

  const snapshotKey = useMemo(
    () => computeTokenSnapshotKey(tokens),
    [tokens]
  );

  return {
    tokens,
    intermediateRecord,
    snapshotKey,
    isFull: tokens.length >= MAX_TOKEN_STREAM_LENGTH,
    isClearConfirmOpen,
    addFingerspelledWord,
    appendVocabGloss,
    editToken,
    moveToken,
    deleteToken,
    requestClear,
    confirmClear,
    cancelClear,
  };
}
