export const SCHEMA_VERSION = '1.0' as const;
export const LOW_CONFIDENCE_THRESHOLD = 0.70;
export const MAX_TOKEN_STREAM_LENGTH = 50;
export const MAX_TOKEN_VALUE_LENGTH = 64;

export type TokenType = 'fingerspell' | 'gloss';

export type TokenSource = 'fingerspelling_buffer' | 'wlasl100_vocab';

export type SpeechRate = 0.8 | 1.0 | 1.2;

export type InterpretErrorKind =
  | 'unconfigured'
  | 'rate_limit'
  | 'validation'
  | 'upstream'
  | 'network';

export interface IntermediateToken {
  id: string;
  type: TokenType;
  value: string;
  confidence: number;
  timestamp: number;
  source: TokenSource;
  edited_by_user: boolean;
  original_value: string | null;
  letter_confidences: number[] | null;
  is_low_confidence: boolean;
}

export interface IntermediateRecord {
  schema_version: typeof SCHEMA_VERSION;
  tokens: IntermediateToken[];
}

export interface InterpretationResult {
  interpretation: string;
  ambiguity_notes: string[];
  clarification_question: string | null;
  low_confidence_tokens: string[];
  model: string;
  mock_mode: boolean;
}
