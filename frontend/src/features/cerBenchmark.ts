import {
  DYNAMIC_SUPPRESSION_MS,
  SPEED_PRESETS,
  type ClassificationResult,
} from '../types/inference';
import { SequenceDecoder } from './sequenceDecoder';

export const FIFTY_WORD_SUITE: readonly string[] = [
  // Double-letter words (10)
  'HELLO',
  'JAZZ',
  'PIZZA',
  'LETTER',
  'BOOK',
  'COFFEE',
  'APPLE',
  'HAPPY',
  'BALLOON',
  'SUCCESS',
  // Dynamic J/Z words (9 additional)
  'JUMP',
  'ZEBRA',
  'QUIZ',
  'FROZEN',
  'OBJECT',
  'MAZE',
  'MAJOR',
  'ZERO',
  'FUZZY',
  // Full A-Z coverage & additional fingerspelling words (31)
  'QUICK',
  'VEXING',
  'WALTZ',
  'OXYGEN',
  'BOX',
  'KAYAK',
  'JINX',
  'GAZE',
  'FIZZ',
  'BUZZ',
  'PUZZLE',
  'SIZZLE',
  'DIZZY',
  'BLIZZARD',
  'JIGSAW',
  'JACKET',
  'JUNGLE',
  'QUARTZ',
  'SPHINX',
  'VORTEX',
  'WIZARD',
  'XENON',
  'YACHT',
  'ZEPHYR',
  'BREEZE',
  'CHEESE',
  'DINNER',
  'SUMMER',
  'WINTER',
  'SPRING',
  'FRIEND',
] as const;

export interface CerWordResult {
  reference: string;
  hypothesis: string;
  edits: number;
}

export interface CerSummary {
  cer: number;
  exactWordMatchRate: number;
  totalEdits: number;
  totalRefChars: number;
}

export interface CerBenchmarkResult extends CerSummary {
  totalWords: number;
  perWord: CerWordResult[];
}

/**
 * Computes exact Levenshtein edit distance between two symbol sequences.
 */
export function computeLevenshteinDistance(ref: string[], hyp: string[]): number {
  const m = ref.length;
  const n = hyp.length;
  if (m === 0) return n;
  if (n === 0) return m;

  let prev = new Array<number>(n + 1);
  let curr = new Array<number>(n + 1);
  for (let j = 0; j <= n; j++) {
    prev[j] = j;
  }

  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    for (let j = 1; j <= n; j++) {
      const cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      curr[j] = Math.min(
        prev[j] + 1,      // deletion
        curr[j - 1] + 1,  // insertion
        prev[j - 1] + cost // substitution
      );
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }

  return prev[n];
}

/**
 * Computes aggregate Character Error Rate (CER) and exact word match rate.
 */
export function computeCer(
  results: Array<{ reference: string; hypothesis: string }>
): CerSummary {
  let totalEdits = 0;
  let totalRefChars = 0;
  let exactMatches = 0;

  for (const row of results) {
    const refChars = Array.from(row.reference);
    const hypChars = Array.from(row.hypothesis);
    const edits = computeLevenshteinDistance(refChars, hypChars);
    totalEdits += edits;
    totalRefChars += refChars.length;
    if (row.reference === row.hypothesis) {
      exactMatches += 1;
    }
  }

  const cer = totalRefChars > 0 ? totalEdits / totalRefChars : totalEdits > 0 ? 1 : 0;
  const exactWordMatchRate = results.length > 0 ? exactMatches / results.length : 1;

  return {
    cer,
    exactWordMatchRate,
    totalEdits,
    totalRefChars,
  };
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeHandAnchors(xOffset: number): Float32Array {
  // 8 floats: Slot 0 Left [0..3], Slot 1 Right [4..7] with dPalm = 1.0
  const anchors = new Float32Array(8);
  anchors[4] = xOffset;
  anchors[5] = 0.0;
  anchors[6] = 0.0;
  anchors[7] = 1.0;
  return anchors;
}

function makeIdleResult(): ClassificationResult {
  return {
    predictedLabel: 'nothing',
    confidence: 0.95,
    runnerUps: [{ label: 'nothing', probability: 0.95 }],
    isIdle: true,
    latencyMs: 1.0,
    source: 'static',
  };
}

function pickSample(
  ch: string,
  perClassSamples: Record<string, ClassificationResult[]> | undefined,
  rng: () => number
): ClassificationResult {
  const pool = perClassSamples?.[ch];
  if (pool && pool.length > 0) {
    const idx = Math.floor(rng() * pool.length);
    return pool[idx];
  }
  const isDynamic = ch === 'J' || ch === 'Z';
  return {
    predictedLabel: ch,
    confidence: 0.96,
    runnerUps: [{ label: ch, probability: 0.96 }],
    isIdle: false,
    latencyMs: 1.0,
    source: isDynamic ? 'dynamic' : 'static',
  };
}

/**
 * Replays the standardized 50-word fingerspelling suite through the real
 * TypeScript SequenceDecoder('balanced') at 30 FPS (33.33 ms/frame).
 */
export function runSequenceDecoderCerBenchmark(
  perClassSamples?: Record<string, ClassificationResult[]>,
  seed = 42
): CerBenchmarkResult {
  const FRAME_MS = 33.33;
  const ACTIVE_FRAMES = 13; // 12 * 33.33 = 399.96 ms >= 375 ms balanced dwell
  const RELEASE_IDLE_FRAMES = 5; // 4 * 33.33 = 133.32 ms >= 120 ms release gap
  const COOLDOWN_IDLE_FRAMES = Math.ceil(SPEED_PRESETS.balanced.cooldownMs / FRAME_MS) + 1;
  const DYNAMIC_IDLE_FRAMES = Math.ceil(DYNAMIC_SUPPRESSION_MS / FRAME_MS) + 1;

  const decoder = new SequenceDecoder('balanced');
  const rng = mulberry32(seed);
  const perWord: CerWordResult[] = [];

  for (const word of FIFTY_WORD_SUITE) {
    decoder.reset();
    let nowMs = 0;
    let committed = '';
    let lateralToggle = false;
    let prevChar: string | null = null;
    let prevWasDynamic = false;

    for (const ch of word) {
      const isDynamic = ch === 'J' || ch === 'Z';

      if (prevChar !== null) {
        // Wait out cooldown / dynamic suppression / release gap between letters
        const idleCount = prevWasDynamic
          ? DYNAMIC_IDLE_FRAMES
          : prevChar === ch
            ? Math.max(COOLDOWN_IDLE_FRAMES, RELEASE_IDLE_FRAMES)
            : COOLDOWN_IDLE_FRAMES;

        const idleAnchors = makeHandAnchors(lateralToggle ? 0.45 : 0.0);
        for (let f = 0; f < idleCount; f++) {
          nowMs += FRAME_MS;
          const snap = decoder.process(makeIdleResult(), idleAnchors, nowMs);
          if (snap.committedChar) {
            committed += snap.committedChar;
          }
        }

        if (prevChar === ch) {
          lateralToggle = !lateralToggle;
        }
      }

      const anchors = makeHandAnchors(lateralToggle ? 0.45 : 0.0);

      if (isDynamic) {
        // Dynamic J/Z commits on a single completed-stroke frame
        nowMs += FRAME_MS;
        const sample = pickSample(ch, perClassSamples, rng);
        const snap = decoder.process(
          { ...sample, source: sample.source ?? 'dynamic' },
          anchors,
          nowMs
        );
        if (snap.committedChar) {
          committed += snap.committedChar;
        }
      } else {
        for (let f = 0; f < ACTIVE_FRAMES; f++) {
          nowMs += FRAME_MS;
          const sample = pickSample(ch, perClassSamples, rng);
          const snap = decoder.process(
            { ...sample, source: sample.source ?? 'static' },
            anchors,
            nowMs
          );
          if (snap.committedChar) {
            committed += snap.committedChar;
          }
        }
      }

      prevChar = ch;
      prevWasDynamic = isDynamic;
    }

    const edits = computeLevenshteinDistance(Array.from(word), Array.from(committed));
    perWord.push({
      reference: word,
      hypothesis: committed,
      edits,
    });
  }

  const summary = computeCer(perWord);
  return {
    ...summary,
    totalWords: FIFTY_WORD_SUITE.length,
    perWord,
  };
}
