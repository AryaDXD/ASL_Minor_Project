// @vitest-environment jsdom
import React from 'react';
import { describe, it, expect, afterEach } from 'vitest';
import { render, screen, cleanup } from '@testing-library/react';
import '@testing-library/jest-dom/vitest';
import { SignReferenceCard } from '../components/SignReferenceCard';

afterEach(() => {
  cleanup();
});

describe('SignReferenceCard', () => {
  it('shows ASL Alphabet reference image in fingerspelling mode', () => {
    render(<SignReferenceCard mode="fingerspelling" />);
    expect(screen.getByText('ASL Alphabet Reference')).toBeInTheDocument();
    const img = screen.getByTestId('sign-reference-image') as HTMLImageElement;
    expect(img.getAttribute('src')).toBe('/references/asl-alphabet.jpg');
  });

  it('switches to WLASL100 ASL Gloss Vocabulary image in vocabulary mode', () => {
    render(<SignReferenceCard mode="vocabulary" />);
    expect(screen.getByText('ASL Gloss Vocabulary (WLASL100)')).toBeInTheDocument();
    const img = screen.getByTestId('sign-reference-image') as HTMLImageElement;
    expect(img.getAttribute('src')).toBe('/references/wlasl100-vocabulary.svg');
  });
});
