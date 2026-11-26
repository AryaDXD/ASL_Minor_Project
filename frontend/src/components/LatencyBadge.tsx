import React from 'react';
import { Cpu } from 'lucide-react';

export interface LatencyBadgeProps {
  latencyMs: number;
  fps?: number;
  isIdle?: boolean;
  className?: string;
}

export const LatencyBadge: React.FC<LatencyBadgeProps> = ({
  latencyMs,
  fps = 0,
  isIdle = false,
  className = '',
}) => {
  const displayLatency = isIdle ? '0.0' : latencyMs.toFixed(1);
  const displayFps = isIdle ? 0 : Math.round(fps);

  return (
    <div
      className={`inline-flex items-center gap-1 px-2 py-1 rounded-full bg-slate-950 border border-slate-800 text-xs font-semibold font-mono tabular-nums whitespace-nowrap text-slate-300 ${className}`}
      data-testid="latency-badge"
      title="Client-side CPU WebAssembly execution latency"
    >
      <Cpu className="w-4 h-4 text-slate-400 flex-shrink-0" />
      <span>{`Inference: ${displayLatency}ms • ${displayFps} FPS • CPU WASM`}</span>
    </div>
  );
};
