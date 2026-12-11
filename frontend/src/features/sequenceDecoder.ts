import {
  DYNAMIC_SUPPRESSION_MS,
  LATERAL_BOUNCE_THRESHOLD,
  RELEASE_GAP_MS,
  SPEED_PRESETS,
  type ClassificationResult,
  type DecoderSnapshot,
  type PredictionSource,
  type SpeedPresetConfig,
  type SpeedPresetId,
} from '../types/inference';

export const INITIAL_DECODER_SNAPSHOT: DecoderSnapshot = {
  candidateLabel: null,
  ghostLabel: null,
  dwellProgress: 0,
  committedChar: null,
  isRepeatGuarded: false,
  isInCooldown: false,
  activeSource: null,
  suppressedLabels: [],
};

interface VoteEntry {
  label: string | null;
  timestampMs: number;
}

interface WristAnchor {
  slot: 'left' | 'right';
  x: number;
  y: number;
  dPalm: number;
}

function normalizeLetterLabel(rawLabel: string | null): string | null {
  if (!rawLabel) return null;
  const normalized = rawLabel.trim().toUpperCase();
  if (normalized === 'NOTHING' || !/^[A-Z]$/.test(normalized)) {
    return null;
  }
  return normalized;
}

function clampUnit(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

function extractActiveAnchor(handAnchors?: Float32Array): WristAnchor | null {
  if (!handAnchors || handAnchors.length < 8) {
    return null;
  }

  // Prefer Right Slot (indices 4..7) if present, else Left Slot (indices 0..3)
  const rightPalm = handAnchors[7];
  if (Number.isFinite(rightPalm) && rightPalm > 1e-6) {
    const rx = handAnchors[4];
    const ry = handAnchors[5];
    if (Number.isFinite(rx) && Number.isFinite(ry)) {
      return { slot: 'right', x: rx, y: ry, dPalm: rightPalm };
    }
  }

  const leftPalm = handAnchors[3];
  if (Number.isFinite(leftPalm) && leftPalm > 1e-6) {
    const lx = handAnchors[0];
    const ly = handAnchors[1];
    if (Number.isFinite(lx) && Number.isFinite(ly)) {
      return { slot: 'left', x: lx, y: ly, dPalm: leftPalm };
    }
  }

  return null;
}

/**
 * Pure TypeScript stateful sequence decoder transforming per-frame static/dynamic
 * classification streams into non-flooding fingerspelled characters.
 */
export class SequenceDecoder {
  private preset: SpeedPresetConfig;
  private isPaused = false;
  private voteWindow: VoteEntry[] = [];
  private candidateLabel: string | null = null;
  private candidateStartMs: number | null = null;
  private lastCommittedLabel: string | null = null;
  private repeatLocked = false;
  private cooldownUntil = 0;
  private dynamicCooldownUntil = 0;
  private suppressedLabels: string[] = [];
  private anchorAtCommit: WristAnchor | null = null;
  private idleStartMs: number | null = null;

  constructor(presetId: SpeedPresetId = 'balanced') {
    this.preset = SPEED_PRESETS[presetId] ?? SPEED_PRESETS.balanced;
  }

  public setPreset(presetId: SpeedPresetId): void {
    const next = SPEED_PRESETS[presetId];
    if (!next || next.id === this.preset.id) return;
    this.preset = next;
    this.candidateLabel = null;
    this.candidateStartMs = null;
    this.voteWindow = [];
  }

  public setPaused(paused: boolean): void {
    this.isPaused = paused;
    if (paused) {
      this.candidateLabel = null;
      this.candidateStartMs = null;
      this.voteWindow = [];
      this.idleStartMs = null;
    }
  }

  public reset(): void {
    this.voteWindow = [];
    this.candidateLabel = null;
    this.candidateStartMs = null;
    this.lastCommittedLabel = null;
    this.repeatLocked = false;
    this.cooldownUntil = 0;
    this.dynamicCooldownUntil = 0;
    this.suppressedLabels = [];
    this.anchorAtCommit = null;
    this.idleStartMs = null;
  }

  public process(
    result: ClassificationResult,
    handAnchors: Float32Array | undefined,
    nowMs: number
  ): DecoderSnapshot {
    const safeNow = Number.isFinite(nowMs) ? nowMs : 0;

    if (this.isPaused) {
      this.candidateLabel = null;
      this.candidateStartMs = null;
      this.voteWindow = [];
      this.idleStartMs = null;
      return { ...INITIAL_DECODER_SNAPSHOT };
    }

    if (safeNow >= this.dynamicCooldownUntil) {
      this.suppressedLabels = [];
    }
    const activeSuppressedLabels =
      safeNow < this.dynamicCooldownUntil ? [...this.suppressedLabels] : [];

    const label = normalizeLetterLabel(result.predictedLabel);
    const source: PredictionSource = result.source ?? 'static';

    // Idle / 'nothing' / sub-threshold handling + release-gap repeat unlock (D-06)
    if (result.isIdle || label === null) {
      this.candidateLabel = null;
      this.candidateStartMs = null;
      this.pushVote(null, safeNow);

      if (this.idleStartMs === null) {
        this.idleStartMs = safeNow;
      }

      if (safeNow - this.idleStartMs >= RELEASE_GAP_MS) {
        this.repeatLocked = false;
        this.voteWindow = [];
      }

      this.candidateLabel = null;
      this.candidateStartMs = null;
      return {
        candidateLabel: null,
        ghostLabel: null,
        dwellProgress: 0,
        committedChar: null,
        isRepeatGuarded: false,
        isInCooldown: safeNow < this.cooldownUntil,
        activeSource: null,
        suppressedLabels: activeSuppressedLabels,
      };
    }

    // Exiting idle into an active prediction: evaluate single-notification zero-presence release gap
    if (this.idleStartMs !== null) {
      if (safeNow - this.idleStartMs >= RELEASE_GAP_MS) {
        this.repeatLocked = false;
        this.voteWindow = [];
      }
      this.idleStartMs = null;
    }

    // Immediate dynamic J/Z commit on completed temporal stroke (D-04)
    if (source === 'dynamic' && (label === 'J' || label === 'Z')) {
      if (safeNow >= this.dynamicCooldownUntil) {
        this.lastCommittedLabel = label;
        this.repeatLocked = true;
        this.cooldownUntil = safeNow + this.preset.cooldownMs;
        this.dynamicCooldownUntil = safeNow + DYNAMIC_SUPPRESSION_MS;
        this.suppressedLabels = label === 'J' ? ['I'] : ['D'];
        this.anchorAtCommit = extractActiveAnchor(handAnchors);
        this.voteWindow = [];
        this.candidateLabel = null;
        this.candidateStartMs = null;

        return {
          candidateLabel: label,
          ghostLabel: null,
          dwellProgress: 1.0,
          committedChar: label,
          isRepeatGuarded: false,
          isInCooldown: true,
          activeSource: 'dynamic',
          suppressedLabels: [...this.suppressedLabels],
        };
      }

      this.candidateLabel = null;
      this.candidateStartMs = null;
      return {
        candidateLabel: null,
        ghostLabel: null,
        dwellProgress: 0,
        committedChar: null,
        isRepeatGuarded: label === this.lastCommittedLabel && this.repeatLocked,
        isInCooldown: safeNow < this.cooldownUntil,
        activeSource: 'dynamic',
        suppressedLabels: activeSuppressedLabels,
      };
    }

    // Post-stroke adjacent static suppression ('I' after 'J', 'D' after 'Z') per D-04
    if (safeNow < this.dynamicCooldownUntil && activeSuppressedLabels.includes(label)) {
      this.candidateLabel = null;
      this.candidateStartMs = null;
      return {
        candidateLabel: null,
        ghostLabel: null,
        dwellProgress: 0,
        committedChar: null,
        isRepeatGuarded: false,
        isInCooldown: safeNow < this.cooldownUntil,
        activeSource: source,
        suppressedLabels: activeSuppressedLabels,
      };
    }

    // Switching to a different static label after cooldown clears repeat lock
    if (label !== this.lastCommittedLabel && safeNow >= this.cooldownUntil) {
      this.repeatLocked = false;
    }

    // Non-flooding consecutive double-letter repeat guard (D-06)
    if (label === this.lastCommittedLabel && this.repeatLocked) {
      if (safeNow >= this.cooldownUntil) {
        const currentAnchor = extractActiveAnchor(handAnchors);
        if (currentAnchor && this.anchorAtCommit && currentAnchor.slot === this.anchorAtCommit.slot) {
          const dSlide =
            Math.hypot(
              currentAnchor.x - this.anchorAtCommit.x,
              currentAnchor.y - this.anchorAtCommit.y
            ) / Math.max(currentAnchor.dPalm, 1e-4);

          if (dSlide + 1e-6 >= LATERAL_BOUNCE_THRESHOLD) {
            this.repeatLocked = false;
            this.voteWindow = [];
            this.candidateLabel = label;
            this.candidateStartMs = safeNow;
          }
        }
      }

      if (this.repeatLocked) {
        this.candidateLabel = null;
        this.candidateStartMs = null;
        return {
          candidateLabel: null,
          ghostLabel: null,
          dwellProgress: 0,
          committedChar: null,
          isRepeatGuarded: true,
          isInCooldown: safeNow < this.cooldownUntil,
          activeSource: 'static',
          suppressedLabels: activeSuppressedLabels,
        };
      }
    }

    // Hold inside refractory cooldown without premature dwell charging
    if (safeNow < this.cooldownUntil) {
      this.candidateLabel = null;
      this.candidateStartMs = null;
      return {
        candidateLabel: null,
        ghostLabel: null,
        dwellProgress: 0,
        committedChar: null,
        isRepeatGuarded: false,
        isInCooldown: true,
        activeSource: source,
        suppressedLabels: activeSuppressedLabels,
      };
    }

    this.pushVote(label, safeNow);
    const { modalLabel, modalCount } = this.computeModalVote();
    const ratio = this.voteWindow.length > 0 ? modalCount / this.voteWindow.length : 0;

    if (modalLabel !== null && ratio >= this.preset.majorityRatio && !this.repeatLocked) {
      if (this.candidateLabel !== modalLabel) {
        this.candidateLabel = modalLabel;
        this.candidateStartMs = safeNow;
      }

      const elapsed = safeNow - (this.candidateStartMs ?? safeNow);
      const dwellProgress = clampUnit(elapsed / this.preset.dwellMs);

      if (elapsed >= this.preset.dwellMs && modalCount >= this.preset.minFrames) {
        this.lastCommittedLabel = modalLabel;
        this.repeatLocked = true;
        this.cooldownUntil = safeNow + this.preset.cooldownMs;
        this.anchorAtCommit = extractActiveAnchor(handAnchors);
        this.candidateLabel = null;
        this.candidateStartMs = null;
        this.voteWindow = [];

        return {
          candidateLabel: null,
          ghostLabel: null,
          dwellProgress: 0,
          committedChar: modalLabel,
          isRepeatGuarded: false,
          isInCooldown: true,
          activeSource: 'static',
          suppressedLabels: activeSuppressedLabels,
        };
      }

      return {
        candidateLabel: modalLabel,
        ghostLabel: modalLabel,
        dwellProgress,
        committedChar: null,
        isRepeatGuarded: false,
        isInCooldown: false,
        activeSource: 'static',
        suppressedLabels: activeSuppressedLabels,
      };
    }

    if (modalLabel !== this.candidateLabel || ratio < this.preset.majorityRatio) {
      this.candidateLabel = null;
      this.candidateStartMs = null;
    }

    return {
      candidateLabel: null,
      ghostLabel: null,
      dwellProgress: 0,
      committedChar: null,
      isRepeatGuarded: false,
      isInCooldown: false,
      activeSource: source,
      suppressedLabels: activeSuppressedLabels,
    };
  }

  private pushVote(label: string | null, nowMs: number): void {
    const maxAgeMs = Math.max(this.preset.dwellMs + 150, 500);
    this.voteWindow.push({ label, timestampMs: nowMs });
    while (this.voteWindow.length > 0 && nowMs - this.voteWindow[0].timestampMs > maxAgeMs) {
      this.voteWindow.shift();
    }
  }

  private computeModalVote(): { modalLabel: string | null; modalCount: number } {
    const counts = new Map<string, number>();
    let modalLabel: string | null = null;
    let modalCount = 0;

    for (const entry of this.voteWindow) {
      if (entry.label === null) continue;
      const nextCount = (counts.get(entry.label) ?? 0) + 1;
      counts.set(entry.label, nextCount);
      if (nextCount > modalCount) {
        modalCount = nextCount;
        modalLabel = entry.label;
      }
    }

    return { modalLabel, modalCount };
  }
}
