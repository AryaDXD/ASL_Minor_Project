import React from 'react';
import { describe, it, expect, vi } from 'vitest';
import { renderToString } from 'react-dom/server';
import {
  FingerspellingBuffer,
  shouldExitEditOnBlur,
  type FingerspellingBufferProps,
} from '../components/FingerspellingBuffer';
import { DecoderControls } from '../components/DecoderControls';
import { ErrorBoundary } from '../components/ErrorBoundary';

function createBufferProps(
  overrides: Partial<FingerspellingBufferProps> = {}
): FingerspellingBufferProps {
  return {
    bufferText: '',
    ghostLabel: null,
    isPaused: false,
    isEditing: false,
    isClearConfirmOpen: false,
    justCommittedPulse: false,
    isClassifierReady: true,
    onBufferTextChange: vi.fn(),
    onInsertSpace: vi.fn(),
    onBackspace: vi.fn(),
    onRequestClear: vi.fn(),
    onConfirmClear: vi.fn(),
    onCancelClear: vi.fn(),
    onTogglePause: vi.fn(),
    onStartEditing: vi.fn(),
    onFinishEditing: vi.fn(),
    ...overrides,
  };
}

describe('FingerspellingBuffer, DecoderControls, and ErrorBoundary', () => {
  describe('FingerspellingBuffer', () => {
    it('renders empty state with Buffer Ready for Spelling and disabled Backspace/Clear buttons', () => {
      const html = renderToString(
        <FingerspellingBuffer {...createBufferProps()} />
      );

      expect(html).toContain('data-testid="fingerspelling-buffer-card"');
      expect(html).toContain('data-testid="fingerspelling-buffer-well"');
      expect(html).toContain('cursor-text');
      expect(html).toContain('Buffer Ready for Spelling');
      expect(html).toContain('0 characters');
      expect(html).toContain('Edit Buffer Text');
      expect(html).toContain('Pause Capture');
      expect(html).toMatch(
        /<button[^>]*disabled=""[^>]*aria-label="Backspace Character"/
      );
      expect(html).toMatch(
        /<button[^>]*disabled=""[^>]*aria-label="Clear Buffer"/
      );
      expect(html).not.toContain('data-testid="buffer-paused-badge"');
    });

    it('renders singular character count, 400ms emerald commit pulse, and muted cursor ghost preview (D-07, D-08)', () => {
      const html = renderToString(
        <FingerspellingBuffer
          {...createBufferProps({
            bufferText: 'H',
            justCommittedPulse: true,
            ghostLabel: 'E',
          })}
        />
      );

      expect(html).toContain('1 character');
      expect(html).not.toContain('1 characters');
      expect(html).toContain('data-testid="buffer-commit-pulse"');
      expect(html).toContain('bg-emerald-950/80 text-emerald-300 ring-1 ring-emerald-500');
      expect(html).toContain('>H<');
      expect(html).toContain('data-testid="buffer-ghost-preview"');
      expect(html).toContain('border-b-2 border-dashed border-slate-500');
      expect(html).toContain('>E<');
      expect(html).toContain('bg-indigo-600');
    });

    it('renders Capture Paused badge and suppresses ghost preview while paused (BUF-03)', () => {
      const html = renderToString(
        <FingerspellingBuffer
          {...createBufferProps({
            bufferText: 'ASL',
            ghostLabel: 'Z',
            isPaused: true,
          })}
        />
      );

      expect(html).toContain('3 characters');
      expect(html).toContain('Capture Paused — Live Recognition Active');
      expect(html).toContain('Resume Capture');
      expect(html).toContain('aria-pressed="true"');
      expect(html).not.toContain('data-testid="buffer-ghost-preview"');
    });

    it('renders inline non-blocking Clear Buffer confirmation with Confirm Clear and Keep Text actions', () => {
      const html = renderToString(
        <FingerspellingBuffer
          {...createBufferProps({
            bufferText: 'HELLO',
            isClearConfirmOpen: true,
          })}
        />
      );

      expect(html).toContain('data-testid="clear-confirm-banner"');
      expect(html).toContain(
        'Clear Buffer: Erase all 5 characters from the fingerspelling buffer?'
      );
      expect(html).toContain('Confirm Clear');
      expect(html).toContain('Keep Text');
    });

    it('renders editable textarea preserving bufferText and exposes shouldExitEditOnBlur guard', () => {
      const html = renderToString(
        <FingerspellingBuffer
          {...createBufferProps({
            bufferText: 'WORLD',
            isEditing: true,
          })}
        />
      );

      expect(html).toContain('data-testid="fingerspelling-edit-textarea"');
      expect(html).toContain('Finish Buffer Edit');
      expect(html).toContain('>WORLD</textarea>');
      expect(html).not.toContain('cursor-text');

      const fakeToggleBtn = { id: 'edit-toggle' } as unknown as EventTarget;
      const fakeExternalEl = { id: 'outside' } as unknown as EventTarget;
      expect(shouldExitEditOnBlur(null, fakeToggleBtn)).toBe(true);
      expect(shouldExitEditOnBlur(fakeExternalEl, fakeToggleBtn)).toBe(true);
      expect(shouldExitEditOnBlur(fakeToggleBtn, fakeToggleBtn)).toBe(false);
    });

    it('mitigates XSS (T-03-07) by escaping bufferText and ghostLabel as pure JSX text nodes', () => {
      const html = renderToString(
        <FingerspellingBuffer
          {...createBufferProps({
            bufferText: '<script>alert("buf")</script>',
            ghostLabel: '<img src=x onerror=alert(1)>',
          })}
        />
      );

      expect(html).not.toContain('<script>alert("buf")</script>');
      expect(html).toContain('&lt;script&gt;alert(&quot;buf&quot;)&lt;/script&gt;');
      expect(html).not.toContain('<img src=x onerror=alert(1)>');
      expect(html).toContain('&lt;img src=x onerror=alert(1)&gt;');
    });
  });

  describe('DecoderControls', () => {
    it('renders Fast/Balanced/Deliberate presets with #4f46e5 active state and silent-by-default sound toggle', () => {
      const html = renderToString(
        <DecoderControls
          presetId="balanced"
          onPresetChange={vi.fn()}
          soundEnabled={false}
          onToggleSound={vi.fn()}
        />
      );

      expect(html).toContain('data-testid="decoder-controls"');
      expect(html).toContain('Fast');
      expect(html).toContain('Balanced');
      expect(html).toContain('Deliberate');
      expect(html).toContain('bg-indigo-600 text-white');
      expect(html).toContain('aria-label="Enable Commit Sound"');
      expect(html).toContain('title="Enable Commit Sound"');
      expect(html).toContain('aria-pressed="false"');
    });

    it('renders Mute Commit Sound when soundEnabled is true', () => {
      const html = renderToString(
        <DecoderControls
          presetId="fast"
          onPresetChange={vi.fn()}
          soundEnabled={true}
          onToggleSound={vi.fn()}
        />
      );

      expect(html).toContain('aria-label="Mute Commit Sound"');
      expect(html).toContain('title="Mute Commit Sound"');
      expect(html).toContain('aria-pressed="true"');
    });
  });

  describe('ErrorBoundary', () => {
    it('renders children when healthy and renders sanitized recovery card without leaking stack traces on error (T-03-08)', () => {
      const healthyHtml = renderToString(
        <ErrorBoundary>
          <div data-testid="healthy-child">Workspace Ready</div>
        </ErrorBoundary>
      );
      expect(healthyHtml).toContain('data-testid="healthy-child"');
      expect(healthyHtml).not.toContain('data-testid="error-boundary-fallback"');

      const secretError = new Error('SECRET_INTERNAL_STACK /src/secret/path.ts:42');
      const nextState = ErrorBoundary.getDerivedStateFromError(secretError);
      expect(nextState).toEqual({ hasError: true });

      const boundary = new ErrorBoundary({
        children: <div>Workspace Ready</div>,
      });
      boundary.state = nextState;
      const fallbackHtml = renderToString(
        boundary.render() as React.ReactElement
      );

      expect(fallbackHtml).toContain('data-testid="error-boundary-fallback"');
      expect(fallbackHtml).toContain('Workspace Error Encountered');
      expect(fallbackHtml).toContain('Reload Application');
      expect(fallbackHtml).toContain('bg-indigo-600');
      expect(fallbackHtml).not.toContain('SECRET_INTERNAL_STACK');
      expect(fallbackHtml).not.toContain('/src/secret/path.ts');
    });
  });
});
