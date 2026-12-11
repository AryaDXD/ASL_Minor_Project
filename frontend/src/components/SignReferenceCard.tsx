import React, { useState } from 'react';
import { BookOpen, ChevronDown, ChevronRight, Maximize2, X } from 'lucide-react';
import type { RecognitionMode } from '../types/inference';

export interface SignReferenceCardProps {
  mode: RecognitionMode;
}

const REFERENCE_CONFIG: Record<
  RecognitionMode,
  {
    title: string;
    badge: string;
    src: string;
    alt: string;
    caption: string;
  }
> = {
  fingerspelling: {
    title: 'ASL Alphabet Reference',
    badge: 'A–Z (incl. J, Z)',
    src: '/references/asl-alphabet.jpg',
    alt: 'American Sign Language Alphabet reference chart showing handshapes for letters A through Z',
    caption: 'Static handshapes (A–I, K–Y) plus dynamic motion letters J and Z.',
  },
  vocabulary: {
    title: 'ASL Gloss Vocabulary (WLASL100)',
    badge: '100 Glosses',
    src: '/references/wlasl100-vocabulary.svg',
    alt: 'WLASL100 ASL Gloss Vocabulary reference chart listing all 100 supported isolated sign glosses',
    caption: 'All 100 isolated ASL word glosses recognized in Vocabulary mode.',
  },
};

export const SignReferenceCard: React.FC<SignReferenceCardProps> = ({ mode }) => {
  const [isOpen, setIsOpen] = useState(true);
  const [isZoomed, setIsZoomed] = useState(false);
  const config = REFERENCE_CONFIG[mode];

  return (
    <>
      <div
        className="bg-slate-900 rounded-xl border border-slate-800 overflow-hidden shadow-xl"
        data-testid="sign-reference-card"
      >
        <button
          type="button"
          onClick={() => setIsOpen((prev) => !prev)}
          className="w-full px-4 py-2 bg-slate-800/60 hover:bg-slate-800/80 transition flex items-center justify-between text-left border-b border-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          aria-expanded={isOpen}
        >
          <div className="flex items-center gap-2">
            <BookOpen className="w-4 h-4 text-indigo-400 flex-shrink-0" />
            <span className="text-sm font-semibold text-slate-200">{config.title}</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold px-2 py-0.5 rounded bg-indigo-950 text-indigo-300 border border-indigo-800 font-mono">
              {config.badge}
            </span>
            {isOpen ? (
              <ChevronDown className="w-4 h-4 text-slate-400 flex-shrink-0" />
            ) : (
              <ChevronRight className="w-4 h-4 text-slate-400 flex-shrink-0" />
            )}
          </div>
        </button>

        {isOpen && (
          <div className="p-3 space-y-2">
            <div className="relative group rounded-lg overflow-hidden border border-slate-800 bg-slate-950">
              <img
                src={config.src}
                alt={config.alt}
                className="w-full h-auto max-h-96 object-contain mx-auto"
                data-testid="sign-reference-image"
              />
              <button
                type="button"
                onClick={() => setIsZoomed(true)}
                className="absolute top-2 right-2 p-1.5 rounded-lg bg-slate-900/80 hover:bg-slate-800 text-slate-200 border border-slate-700 opacity-80 group-hover:opacity-100 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                aria-label="Expand reference chart"
                title="Expand reference chart"
              >
                <Maximize2 className="w-4 h-4" />
              </button>
            </div>
            <p className="text-xs text-slate-400">{config.caption}</p>
          </div>
        )}
      </div>

      {isZoomed && (
        <div
          className="fixed inset-0 z-50 bg-slate-950/90 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setIsZoomed(false)}
          role="dialog"
          aria-modal="true"
          aria-label={config.title}
        >
          <div
            className="relative max-w-4xl w-full max-h-[90vh] bg-slate-900 border border-slate-700 rounded-2xl p-4 shadow-2xl flex flex-col gap-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold text-slate-100">{config.title}</span>
              <button
                type="button"
                onClick={() => setIsZoomed(false)}
                className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700"
                aria-label="Close expanded reference chart"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="overflow-auto rounded-lg bg-slate-950 border border-slate-800">
              <img
                src={config.src}
                alt={config.alt}
                className="w-full h-auto object-contain mx-auto"
              />
            </div>
          </div>
        </div>
      )}
    </>
  );
};
