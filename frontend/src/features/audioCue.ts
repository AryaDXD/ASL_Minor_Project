/**
 * Opt-in Web Audio API commit cue synthesizer (< 40ms subtle triangle click).
 * Defaults silent and catches all audio policy / headless environment errors (T-03-04).
 */
export class CommitAudioCue {
  private ctx: AudioContext | null = null;

  public unlock(): void {
    try {
      const AudioCtx =
        typeof window !== 'undefined'
          ? window.AudioContext ||
            (window as unknown as { webkitAudioContext?: typeof AudioContext })
              .webkitAudioContext
          : undefined;

      if (!AudioCtx) return;

      if (!this.ctx) {
        this.ctx = new AudioCtx();
      }

      if (this.ctx.state === 'suspended') {
        const resumeResult = this.ctx.resume();
        if (resumeResult && typeof resumeResult.catch === 'function') {
          void resumeResult.catch(() => {
            // Silent fallback when browser autoplay policy rejects resume
          });
        }
      }
    } catch {
      // Silent fallback if AudioContext is unavailable or blocked
    }
  }

  public playCommitClick(): void {
    try {
      if (!this.ctx || this.ctx.state !== 'running') return;

      const now = this.ctx.currentTime;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();

      osc.type = 'triangle';
      osc.frequency.setValueAtTime(880, now);
      osc.frequency.exponentialRampToValueAtTime(660, now + 0.032);

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.06, now + 0.004);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.036);

      osc.connect(gain);
      gain.connect(this.ctx.destination);

      osc.onended = () => {
        try {
          osc.disconnect();
          gain.disconnect();
        } catch {
          // Ignore node disconnect cleanup failures
        }
      };

      osc.start(now);
      osc.stop(now + 0.038);
    } catch {
      // Never interrupt buffer operations if audio synthesis throws
    }
  }
}
