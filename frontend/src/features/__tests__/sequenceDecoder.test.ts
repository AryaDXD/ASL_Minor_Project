import { describe, it, expect } from 'vitest';
import { SequenceDecoder, INITIAL_DECODER_SNAPSHOT } from '../sequenceDecoder';
import {
  DYNAMIC_SUPPRESSION_MS,
  LATERAL_BOUNCE_THRESHOLD,
  RELEASE_GAP_MS,
  SPEED_PRESETS,
  type ClassificationResult,
  type PredictionSource,
} from '../../types/inference';

function makeResult(
  predictedLabel: string | null,
  options: {
    confidence?: number;
    isIdle?: boolean;
    source?: PredictionSource;
  } = {}
): ClassificationResult {
  const isIdle = options.isIdle ?? predictedLabel === null;
  return {
    predictedLabel,
    confidence: options.confidence ?? (isIdle ? 0 : 0.92),
    runnerUps: [],
    isIdle,
    latencyMs: 2.0,
    source: options.source ?? 'static',
  };
}

function makeRightAnchors(wx: number, wy: number, dPalm = 0.2): Float32Array {
  const anchors = new Float32Array(8);
  anchors[4] = wx;
  anchors[5] = wy;
  anchors[6] = 0;
  anchors[7] = dPalm;
  return anchors;
}

function makeLeftAnchors(wx: number, wy: number, dPalm = 0.2): Float32Array {
  const anchors = new Float32Array(8);
  anchors[0] = wx;
  anchors[1] = wy;
  anchors[2] = 0;
  anchors[3] = dPalm;
  return anchors;
}

describe('sequenceDecoder: temporal dwell & repeat-guard suite', () => {
  it('starts from clean idle INITIAL_DECODER_SNAPSHOT', () => {
    expect(INITIAL_DECODER_SNAPSHOT).toEqual({
      candidateLabel: null,
      ghostLabel: null,
      dwellProgress: 0,
      committedChar: null,
      isRepeatGuarded: false,
      isInCooldown: false,
      activeSource: null,
      suppressedLabels: [],
    });
  });

  it('holds ghost preview at 374ms and commits once at 375ms with >= 5 frames under Balanced preset', () => {
    const decoder = new SequenceDecoder('balanced');

    const s1 = decoder.process(makeResult('A'), undefined, 0);
    expect(s1.candidateLabel).toBe('A');
    expect(s1.ghostLabel).toBe('A');
    expect(s1.dwellProgress).toBe(0);
    expect(s1.committedChar).toBeNull();

    const s2 = decoder.process(makeResult('A'), undefined, 100);
    expect(s2.committedChar).toBeNull();
    expect(s2.dwellProgress).toBeCloseTo(100 / 375, 5);

    decoder.process(makeResult('A'), undefined, 200);

    // 4th frame at 374ms: 1ms and 1 frame short of Balanced commit threshold
    const s4 = decoder.process(makeResult('A'), undefined, 374);
    expect(s4.committedChar).toBeNull();
    expect(s4.candidateLabel).toBe('A');
    expect(s4.ghostLabel).toBe('A');
    expect(s4.dwellProgress).toBeCloseTo(374 / 375, 5);
    expect(s4.dwellProgress).toBeLessThan(1);

    // 5th frame at 375ms crosses both dwellMs=375 and minFrames=5
    const s5 = decoder.process(makeResult('A'), undefined, 375);
    expect(s5.committedChar).toBe('A');
    expect(s5.ghostLabel).toBeNull();
    expect(s5.isInCooldown).toBe(true);
    expect(s5.activeSource).toBe('static');
  });

  it('requires minimum frame count even when elapsed wall-clock exceeds 375ms', () => {
    const decoder = new SequenceDecoder('balanced');

    decoder.process(makeResult('B'), undefined, 0);
    decoder.process(makeResult('B'), undefined, 150);
    decoder.process(makeResult('B'), undefined, 300);
    // 4th frame at 400ms (> 375ms, but only 4 frames < minFrames=5): holds preview clamped at 1.0
    const s4 = decoder.process(makeResult('B'), undefined, 400);
    expect(s4.committedChar).toBeNull();
    expect(s4.ghostLabel).toBe('B');
    expect(s4.dwellProgress).toBe(1);

    // 5th frame commits
    const s5 = decoder.process(makeResult('B'), undefined, 433);
    expect(s5.committedChar).toBe('B');
  });

  it('enforces Fast preset (240ms / 65% / 4 frames / 280ms cooldown) and boundary minus-1ms/frame', () => {
    expect(SPEED_PRESETS.fast).toEqual({
      id: 'fast',
      label: 'Fast',
      dwellMs: 240,
      majorityRatio: 0.65,
      minFrames: 4,
      cooldownMs: 280,
    });

    const decoder = new SequenceDecoder('fast');
    decoder.process(makeResult('H'), undefined, 0);
    decoder.process(makeResult('H'), undefined, 80);
    const s3 = decoder.process(makeResult('H'), undefined, 239);
    expect(s3.committedChar).toBeNull();
    expect(s3.dwellProgress).toBeCloseTo(239 / 240, 5);

    const s4 = decoder.process(makeResult('H'), undefined, 240);
    expect(s4.committedChar).toBe('H');
    expect(s4.isInCooldown).toBe(true);

    // Switching to 'I' inside 280ms cooldown stays gated until t = 520ms
    const gated = decoder.process(makeResult('I'), undefined, 519);
    expect(gated.isInCooldown).toBe(true);
    expect(gated.committedChar).toBeNull();
    expect(gated.ghostLabel).toBeNull();

    const active = decoder.process(makeResult('I'), undefined, 520);
    expect(active.isInCooldown).toBe(false);
    expect(active.candidateLabel).toBe('I');
    expect(active.ghostLabel).toBe('I');
  });

  it('enforces Deliberate preset (625ms / 80% / 7 frames / 550ms cooldown) and boundary minus-1 frame', () => {
    expect(SPEED_PRESETS.deliberate).toEqual({
      id: 'deliberate',
      label: 'Deliberate',
      dwellMs: 625,
      majorityRatio: 0.80,
      minFrames: 7,
      cooldownMs: 550,
    });

    const decoder = new SequenceDecoder('deliberate');
    const timestamps = [0, 100, 200, 300, 400, 624];
    for (let i = 0; i < timestamps.length; i++) {
      const snap = decoder.process(makeResult('K'), undefined, timestamps[i]);
      expect(snap.committedChar).toBeNull();
    }

    // 7th frame at 625ms commits
    const commitSnap = decoder.process(makeResult('K'), undefined, 625);
    expect(commitSnap.committedChar).toBe('K');
  });

  it('rejects 50/50 tie splits below majorityRatio and resets ghost preview on idle', () => {
    const decoder = new SequenceDecoder('fast');

    decoder.process(makeResult('A'), undefined, 0);
    decoder.process(makeResult('A'), undefined, 80);
    decoder.process(makeResult('B'), undefined, 160);
    const tie = decoder.process(makeResult('B'), undefined, 240);

    expect(tie.committedChar).toBeNull();
    expect(tie.ghostLabel).toBeNull();
    expect(tie.dwellProgress).toBe(0);

    // Build up candidate then clear via idle
    decoder.reset();
    decoder.process(makeResult('C'), undefined, 0);
    const charging = decoder.process(makeResult('C'), undefined, 120);
    expect(charging.ghostLabel).toBe('C');
    expect(charging.dwellProgress).toBeCloseTo(0.5, 5);

    const idle = decoder.process(makeResult(null, { isIdle: true }), undefined, 150);
    expect(idle.ghostLabel).toBeNull();
    expect(idle.candidateLabel).toBeNull();
    expect(idle.dwellProgress).toBe(0);
    expect(idle.committedChar).toBeNull();
  });

  it('never auto-repeats across > 2000ms of continuous static hold (D-06)', () => {
    const decoder = new SequenceDecoder('balanced');
    const anchors = makeRightAnchors(0.5, 0.5, 0.2);
    const committed: string[] = [];

    for (let t = 0; t <= 2400; t += 40) {
      const snap = decoder.process(makeResult('L'), anchors, t);
      if (snap.committedChar) {
        committed.push(snap.committedChar);
      }
      if (committed.length === 1 && !snap.committedChar) {
        expect(snap.isRepeatGuarded).toBe(true);
        expect(snap.dwellProgress).toBe(0);
        expect(snap.ghostLabel).toBeNull();
      }
    }

    expect(committed).toEqual(['L']);
  });

  it('unlocks consecutive double letter ("LL") after multi-frame >= 120ms idle release gap', () => {
    const decoder = new SequenceDecoder('fast');
    const committed: string[] = [];

    // Commit first 'L' at 240ms (4 frames)
    for (const t of [0, 80, 160, 240]) {
      const s = decoder.process(makeResult('L'), undefined, t);
      if (s.committedChar) committed.push(s.committedChar);
    }
    expect(committed).toEqual(['L']);

    // Hold through cooldown (240 + 280 = 520ms) -> repeat guarded
    const guarded = decoder.process(makeResult('L'), undefined, 550);
    expect(guarded.isRepeatGuarded).toBe(true);

    // Multi-frame idle release gap >= 120ms
    decoder.process(makeResult(null, { isIdle: true }), undefined, 600);
    decoder.process(makeResult(null, { isIdle: true }), undefined, 660);
    decoder.process(makeResult(null, { isIdle: true }), undefined, 600 + RELEASE_GAP_MS);

    // Second 'L' commits cleanly
    for (const t of [750, 830, 910, 990]) {
      const s = decoder.process(makeResult('L'), undefined, t);
      if (s.committedChar) committed.push(s.committedChar);
    }
    expect(committed).toEqual(['L', 'L']);
  });

  it('handles single-idle-notification zero-presence release gap (>= 120ms unlocks, 119ms stays locked)', () => {
    // Subcase 1: 119ms single idle gap keeps repeatLocked = true
    const shortGapDecoder = new SequenceDecoder('fast');
    for (const t of [0, 80, 160, 240]) {
      shortGapDecoder.process(makeResult('L'), undefined, t);
    }

    // Single idle notification at t = 1000ms
    shortGapDecoder.process(makeResult(null, { isIdle: true }), undefined, 1000);
    // Active 'L' returns at t = 1119ms (119ms elapsed < 120ms, only 1 idle frame)
    const stillLocked = shortGapDecoder.process(makeResult('L'), undefined, 1119);
    expect(stillLocked.isRepeatGuarded).toBe(true);
    expect(stillLocked.dwellProgress).toBe(0);
    expect(stillLocked.ghostLabel).toBeNull();

    // Subcase 2: 120ms single idle gap unlocks repeatLocked = false and commits "LL"
    const fullGapDecoder = new SequenceDecoder('fast');
    const committed: string[] = [];
    for (const t of [0, 80, 160, 240]) {
      const s = fullGapDecoder.process(makeResult('L'), undefined, t);
      if (s.committedChar) committed.push(s.committedChar);
    }

    // Single idle notification at t = 1000ms (e.g. useAlphabetClassifier zero-presence bypass)
    fullGapDecoder.process(makeResult(null, { isIdle: true }), undefined, 1000);
    // Active 'L' returns at t = 1120ms (120ms elapsed >= RELEASE_GAP_MS)
    const unlocked = fullGapDecoder.process(makeResult('L'), undefined, 1120);
    expect(unlocked.isRepeatGuarded).toBe(false);
    expect(unlocked.candidateLabel).toBe('L');
    expect(unlocked.ghostLabel).toBe('L');

    for (const t of [1200, 1280, 1360]) {
      const s = fullGapDecoder.process(makeResult('L'), undefined, t);
      if (s.committedChar) committed.push(s.committedChar);
    }
    expect(committed).toEqual(['L', 'L']);
  });

  it('unlocks consecutive double letter ("OO") only when post-cooldown lateral bounce >= 0.35 * d_palm (D-06)', () => {
    const decoder = new SequenceDecoder('balanced');
    const dPalm = 0.20;
    const baseAnchors = makeLeftAnchors(0.50, 0.50, dPalm);
    const committed: string[] = [];

    for (const t of [0, 95, 190, 285, 375]) {
      const s = decoder.process(makeResult('O'), baseAnchors, t);
      if (s.committedChar) committed.push(s.committedChar);
    }
    expect(committed).toEqual(['O']);

    // At t = 800ms (>= 375 + 400 = 775ms cooldown), 0.34 * dPalm stays locked
    const smallSlide = makeLeftAnchors(0.50 + 0.34 * dPalm, 0.50, dPalm);
    const locked = decoder.process(makeResult('O'), smallSlide, 800);
    expect(locked.isRepeatGuarded).toBe(true);
    expect(locked.dwellProgress).toBe(0);
    expect(locked.ghostLabel).toBeNull();

    // At t = 850ms, 0.35 * dPalm unlocks repeat guard and starts fresh dwell
    const bounceAnchors = makeLeftAnchors(0.50 + LATERAL_BOUNCE_THRESHOLD * dPalm, 0.50, dPalm);
    const unlocked = decoder.process(makeResult('O'), bounceAnchors, 850);
    expect(unlocked.isRepeatGuarded).toBe(false);
    expect(unlocked.candidateLabel).toBe('O');
    expect(unlocked.ghostLabel).toBe('O');

    for (const t of [945, 1040, 1135, 1225]) {
      const s = decoder.process(makeResult('O'), bounceAnchors, t);
      if (s.committedChar) committed.push(s.committedChar);
    }
    expect(committed).toEqual(['O', 'O']);
  });

  it('prefers Right Slot (4..7) anchors over Left Slot (0..3) when both are populated', () => {
    const decoder = new SequenceDecoder('fast');
    const bothBase = new Float32Array(8);
    // Left slot at (0.2, 0.2), Right slot at (0.8, 0.5)
    bothBase[0] = 0.2;
    bothBase[1] = 0.2;
    bothBase[3] = 0.2;
    bothBase[4] = 0.8;
    bothBase[5] = 0.5;
    bothBase[7] = 0.2;

    for (const t of [0, 80, 160, 240]) {
      decoder.process(makeResult('E'), bothBase, t);
    }

    // Move ONLY Left slot by 0.50 * dPalm while Right slot stays stationary -> stays locked because Right slot is preferred
    const leftMovedOnly = new Float32Array(bothBase);
    leftMovedOnly[0] = 0.2 + 0.5 * 0.2;
    const stillLocked = decoder.process(makeResult('E'), leftMovedOnly, 600);
    expect(stillLocked.isRepeatGuarded).toBe(true);

    // Move Right slot by 0.35 * dPalm -> unlocks
    const rightMoved = new Float32Array(bothBase);
    rightMoved[4] = 0.8 + LATERAL_BOUNCE_THRESHOLD * 0.2;
    const unlocked = decoder.process(makeResult('E'), rightMoved, 650);
    expect(unlocked.isRepeatGuarded).toBe(false);
    expect(unlocked.candidateLabel).toBe('E');
  });

  it('commits dynamic J/Z immediately and suppresses adjacent static I/D for 500ms (D-04)', () => {
    const decoder = new SequenceDecoder('balanced');

    // Dynamic J at t = 1000ms -> commits immediately, suppresses static I until 1500ms
    const jSnap = decoder.process(makeResult('J', { source: 'dynamic' }), undefined, 1000);
    expect(jSnap.committedChar).toBe('J');
    expect(jSnap.dwellProgress).toBe(1);
    expect(jSnap.suppressedLabels).toEqual(['I']);

    // Static I during [1000, 1500) is suppressed
    const suppressedI1 = decoder.process(makeResult('I'), undefined, 1410);
    expect(suppressedI1.committedChar).toBeNull();
    expect(suppressedI1.ghostLabel).toBeNull();
    expect(suppressedI1.dwellProgress).toBe(0);
    expect(suppressedI1.suppressedLabels).toEqual(['I']);

    const suppressedI2 = decoder.process(makeResult('I'), undefined, 1000 + DYNAMIC_SUPPRESSION_MS - 1);
    expect(suppressedI2.ghostLabel).toBeNull();
    expect(suppressedI2.dwellProgress).toBe(0);

    // At t = 1501ms (> 500ms), I is re-enabled and begins charging cleanly
    const enabledI = decoder.process(makeResult('I'), undefined, 1501);
    expect(enabledI.suppressedLabels).toEqual([]);
    expect(enabledI.candidateLabel).toBe('I');
    expect(enabledI.ghostLabel).toBe('I');

    // Dynamic Z at t = 2000ms -> commits immediately, suppresses static D for 500ms
    const zSnap = decoder.process(makeResult('Z', { source: 'dynamic' }), undefined, 2000);
    expect(zSnap.committedChar).toBe('Z');
    expect(zSnap.suppressedLabels).toEqual(['D']);

    const suppressedD = decoder.process(makeResult('D'), undefined, 2499);
    expect(suppressedD.ghostLabel).toBeNull();
    expect(suppressedD.dwellProgress).toBe(0);
    expect(suppressedD.suppressedLabels).toEqual(['D']);

    const enabledD = decoder.process(makeResult('D'), undefined, 2501);
    expect(enabledD.suppressedLabels).toEqual([]);
    expect(enabledD.candidateLabel).toBe('D');
  });

  it('clears in-flight candidate/dwell when paused and ignores incoming frames while paused', () => {
    const decoder = new SequenceDecoder('fast');

    decoder.process(makeResult('M'), undefined, 0);
    const active = decoder.process(makeResult('M'), undefined, 120);
    expect(active.ghostLabel).toBe('M');
    expect(active.dwellProgress).toBeCloseTo(0.5, 5);

    decoder.setPaused(true);
    const pausedSnap = decoder.process(makeResult('M'), undefined, 300);
    expect(pausedSnap).toEqual(INITIAL_DECODER_SNAPSHOT);

    // Resuming requires fresh full dwell without carrying pre-pause votes
    decoder.setPaused(false);
    const firstAfterResume = decoder.process(makeResult('M'), undefined, 500);
    expect(firstAfterResume.committedChar).toBeNull();
    expect(firstAfterResume.dwellProgress).toBe(0);
    expect(firstAfterResume.ghostLabel).toBe('M');
  });

  it('normalizes lowercase input tokens and ignores non-letter / nothing labels', () => {
    const decoder = new SequenceDecoder('balanced');

    const s1 = decoder.process(makeResult('c'), undefined, 0);
    expect(s1.candidateLabel).toBe('C');
    expect(s1.ghostLabel).toBe('C');

    const idleSnap = decoder.process(makeResult('nothing', { isIdle: false }), undefined, 50);
    expect(idleSnap.candidateLabel).toBeNull();
    expect(idleSnap.ghostLabel).toBeNull();
    expect(idleSnap.dwellProgress).toBe(0);
    expect(idleSnap.committedChar).toBeNull();
  });

  it('does not unlock repeatLocked on 3 consecutive idle frames spanning < 120ms at 30 FPS (WR-02)', () => {
    const decoder = new SequenceDecoder('fast');
    const committed: string[] = [];

    for (const t of [0, 80, 160, 240]) {
      const s = decoder.process(makeResult('L'), undefined, t);
      if (s.committedChar) committed.push(s.committedChar);
    }
    expect(committed).toEqual(['L']);

    // Advance past fast cooldown (240 + 280 = 520ms)
    const baseT = 600;
    decoder.process(makeResult(null, { isIdle: true }), undefined, baseT + 33);
    decoder.process(makeResult(null, { isIdle: true }), undefined, baseT + 66);
    decoder.process(makeResult(null, { isIdle: true }), undefined, baseT + 99);

    // 3 idle frames spanning only 66ms (< 120ms RELEASE_GAP_MS) must stay locked
    const resumedTooSoon = decoder.process(makeResult('L'), undefined, baseT + 105);
    expect(resumedTooSoon.isRepeatGuarded).toBe(true);
    expect(resumedTooSoon.committedChar).toBeNull();

    // Feed an idle gap spanning >= 120ms (t+200ms -> t+320ms)
    decoder.process(makeResult(null, { isIdle: true }), undefined, baseT + 200);
    decoder.process(makeResult(null, { isIdle: true }), undefined, baseT + 320);

    for (const t of [baseT + 360, baseT + 440, baseT + 520, baseT + 600]) {
      const s = decoder.process(makeResult('L'), undefined, t);
      if (s.committedChar) committed.push(s.committedChar);
    }
    expect(committed).toEqual(['L', 'L']);
  });

  it('prevents cross-slot second hand from triggering lateral-bounce repeat unlock (IN-03)', () => {
    const decoder = new SequenceDecoder('fast');
    const leftOnly = new Float32Array([0.4, 0.5, 0, 0.2, 0, 0, 0, 0]);
    const committed: string[] = [];

    for (const t of [0, 80, 160, 240]) {
      const s = decoder.process(makeResult('L'), leftOnly, t);
      if (s.committedChar) committed.push(s.committedChar);
    }
    expect(committed).toEqual(['L']);

    // Advance past fast cooldown (240 + 280 = 520ms) and introduce displaced Right-slot hand
    const bothWithDisplacedRight = new Float32Array([0.4, 0.5, 0, 0.2, 0.8, 0.5, 0, 0.2]);
    const crossSlot = decoder.process(makeResult('L'), bothWithDisplacedRight, 600);
    expect(crossSlot.isRepeatGuarded).toBe(true);
    expect(crossSlot.committedChar).toBeNull();
  });
});
