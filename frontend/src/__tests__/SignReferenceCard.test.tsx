import { renderToStaticMarkup } from 'react-dom/server';
import { describe, it, expect } from 'vitest';
import { SignReferenceCard } from '../components/SignReferenceCard';

describe('SignReferenceCard', () => {
  it('shows ASL Alphabet reference image in fingerspelling mode', () => {
    const html = renderToStaticMarkup(<SignReferenceCard mode="fingerspelling" />);
    expect(html).toContain('ASL Alphabet Reference');
    expect(html).toContain('/references/asl-alphabet.jpg');
  });

  it('switches to WLASL100 ASL Gloss Vocabulary image in vocabulary mode', () => {
    const html = renderToStaticMarkup(<SignReferenceCard mode="vocabulary" />);
    expect(html).toContain('ASL Gloss Vocabulary (WLASL100)');
    expect(html).toContain('/references/wlasl100-vocabulary.svg');
  });
});
