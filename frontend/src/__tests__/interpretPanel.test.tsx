import { describe, it, expect, vi, afterEach } from 'vitest';
import React from 'react';
import { renderToString } from 'react-dom/server';
import { InterpretationPanel } from '../components/InterpretationPanel';
import {
  InterpretClientError,
  interpretTokens,
  resolveInterpretEndpoint,
} from '../features/interpretClient';
import {
  cancelSpeech,
  isSpeechSynthesisSupported,
  speakText,
} from '../hooks/useSpeechSynthesis';
import type { IntermediateRecord, InterpretationResult } from '../types/interpret';

const SAMPLE_RECORD: IntermediateRecord = {
  schema_version: '1.0',
  tokens: [
    {
      id: 'gl-1',
      type: 'gloss',
      value: 'HELLO',
      confidence: 0.94,
      timestamp: 1733900000000,
      source: 'wlasl100_vocab',
      edited_by_user: false,
      original_value: null,
      letter_confidences: null,
      is_low_confidence: false,
    },
  ],
};

describe('interpretClient (POST /api/v1/interpret)', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('defaults endpoint to /api/v1/interpret and resolves 200 InterpretationResult', async () => {
    const mockResponse: InterpretationResult = {
      interpretation: 'Hello!',
      ambiguity_notes: [],
      clarification_question: null,
      low_confidence_tokens: [],
      model: 'mock-asl-interpreter-v1',
      mock_mode: true,
    };

    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => mockResponse,
    });
    vi.stubGlobal('fetch', fetchMock);

    expect(resolveInterpretEndpoint()).toBe('/api/v1/interpret');
    const result = await interpretTokens(SAMPLE_RECORD);
    expect(result).toEqual(mockResponse);
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/v1/interpret',
      expect.objectContaining({
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(SAMPLE_RECORD),
      })
    );
  });

  it('maps 503 to unconfigured UI-SPEC error message', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({ ok: false, status: 503 })
    );

    await expect(interpretTokens(SAMPLE_RECORD)).rejects.toMatchObject({
      name: 'InterpretClientError',
      kind: 'unconfigured',
      status: 503,
      message:
        'Interpretation Unavailable: LLM service is not configured on the backend. Set LLM_API_KEY or enable LLM_MOCK_MODE=true and retry.',
    });
  });

  it('maps 429 to rate_limit UI-SPEC error message', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({ ok: false, status: 429 })
    );

    await expect(interpretTokens(SAMPLE_RECORD)).rejects.toMatchObject({
      name: 'InterpretClientError',
      kind: 'rate_limit',
      status: 429,
      message:
        'Too Many Requests: Rate limit reached. Wait a moment before requesting another interpretation.',
    });
  });

  it('maps 422 to validation error and network rejection to network UI-SPEC error message', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({ ok: false, status: 422 })
    );

    await expect(interpretTokens(SAMPLE_RECORD)).rejects.toBeInstanceOf(
      InterpretClientError
    );

    vi.stubGlobal(
      'fetch',
      vi.fn().mockRejectedValue(new TypeError('Failed to fetch'))
    );

    await expect(interpretTokens(SAMPLE_RECORD)).rejects.toMatchObject({
      name: 'InterpretClientError',
      kind: 'network',
      message:
        'Interpretation Failed: Could not reach the translation backend. Verify the FastAPI server is running and retry.',
    });
  });
});

describe('useSpeechSynthesis helpers (Web Speech API)', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('returns false cleanly when speechSynthesis is unavailable in Node/unsupported browser', () => {
    expect(isSpeechSynthesisSupported()).toBe(false);
    expect(speakText('Hello world', 1.0)).toBe(false);
  });

  it('cancels prior speech, sets rate (0.8x / 1.0x / 1.2x), and invokes speak() when supported', () => {
    const cancelMock = vi.fn();
    const speakMock = vi.fn();
    const createdUtterances: Array<{
      text: string;
      rate: number;
      onend?: () => void;
      onerror?: () => void;
    }> = [];

    class MockSpeechSynthesisUtterance {
      text: string;
      rate = 1.0;
      onend?: () => void;
      onerror?: () => void;
      constructor(text: string) {
        this.text = text;
        createdUtterances.push(this);
      }
    }

    vi.stubGlobal('window', {
      speechSynthesis: {
        cancel: cancelMock,
        speak: speakMock,
      },
    });
    vi.stubGlobal('SpeechSynthesisUtterance', MockSpeechSynthesisUtterance);

    expect(isSpeechSynthesisSupported()).toBe(true);
    expect(speakText('   ', 1.0)).toBe(false);
    expect(speakMock).not.toHaveBeenCalled();

    const onEnd = vi.fn();
    for (const rate of [0.8, 1.0, 1.2] as const) {
      expect(speakText('Hello world', rate, onEnd)).toBe(true);
      const last = createdUtterances[createdUtterances.length - 1];
      expect(last.rate).toBe(rate);
    }

    expect(cancelMock).toHaveBeenCalledTimes(3);
    expect(speakMock).toHaveBeenCalledTimes(3);

    createdUtterances[0].onend?.();
    expect(onEnd).toHaveBeenCalledTimes(1);

    cancelSpeech();
    expect(cancelMock).toHaveBeenCalledTimes(4);
  });
});

describe('InterpretationPanel SSR rendering', () => {
  const noop = () => {};

  it('renders empty, loading, error, and unsupported TTS states per UI-SPEC', () => {
    const emptyHtml = renderToString(
      React.createElement(InterpretationPanel, {
        tokenCount: 0,
        result: null,
        isLoading: false,
        isStale: false,
        errorMessage: null,
        onInterpret: noop,
        isTtsSupported: false,
        isSpeaking: false,
        speechRate: 1.0,
        onSpeechRateChange: noop,
        onToggleTts: noop,
      })
    );

    expect(emptyHtml).toContain('AI Interpretation');
    expect(emptyHtml).toContain('Interpret with AI');
    expect(emptyHtml).toContain('Ready to Interpret');
    expect(emptyHtml).toContain('Speech synthesis unavailable in this browser');
    expect(emptyHtml).toContain(
      'AI Interpretation is generated from recognized CV tokens and is not a certified ASL interpreter.'
    );
    expect(emptyHtml).toContain('0.8x');
    expect(emptyHtml).toContain('1.0x');
    expect(emptyHtml).toContain('1.2x');

    const loadingHtml = renderToString(
      React.createElement(InterpretationPanel, {
        tokenCount: 2,
        result: null,
        isLoading: true,
        isStale: false,
        errorMessage: null,
        onInterpret: noop,
        isTtsSupported: true,
        isSpeaking: false,
        speechRate: 1.0,
        onSpeechRateChange: noop,
        onToggleTts: noop,
      })
    );
    expect(loadingHtml).toContain('Interpreting…');

    const errorHtml = renderToString(
      React.createElement(InterpretationPanel, {
        tokenCount: 2,
        result: null,
        isLoading: false,
        isStale: false,
        errorMessage:
          'Interpretation Unavailable: LLM service is not configured on the backend. Set LLM_API_KEY or enable LLM_MOCK_MODE=true and retry.',
        onInterpret: noop,
        isTtsSupported: true,
        isSpeaking: false,
        speechRate: 1.0,
        onSpeechRateChange: noop,
        onToggleTts: noop,
      })
    );
    expect(errorHtml).toContain('Interpretation Unavailable');
    expect(errorHtml).toContain('data-testid="interpretation-error-alert"');
  });

  it('renders populated result with mock/model badge, stale banner, guardrail notes, Copy, and Play/Stop Audio', () => {
    const populatedResult: InterpretationResult = {
      interpretation: 'I need the book.',
      ambiguity_notes: ['BOOK had low CV confidence (0.58).'],
      clarification_question: 'Did you mean a specific textbook?',
      low_confidence_tokens: ['BOOK'],
      model: 'mock-asl-interpreter-v1',
      mock_mode: true,
    };

    const html = renderToString(
      React.createElement(InterpretationPanel, {
        tokenCount: 3,
        result: populatedResult,
        isLoading: false,
        isStale: true,
        errorMessage: null,
        onInterpret: noop,
        isTtsSupported: true,
        isSpeaking: true,
        speechRate: 1.2,
        onSpeechRateChange: noop,
        onToggleTts: noop,
      })
    );

    expect(html).toContain('AI Interpretation');
    expect(html).toContain('Mock Mode');
    expect(html).toContain('Outdated — tokens modified');
    expect(html).toContain('I need the book.');
    expect(html).toContain('BOOK had low CV confidence (0.58).');
    expect(html).toContain('Did you mean a specific textbook?');
    expect(html).toContain('Low-Confidence Tokens Flagged');
    expect(html).toContain('Copy Translation');
    expect(html).toContain('Stop Audio');

    for (const forbidden of ['Phase 05', 'INT-01', 'INT-02', 'LLM-01', 'LLM-02', 'LLM-03', 'TTS-01', 'D-04']) {
      expect(html).not.toContain(forbidden);
    }
  });
});
