import React from 'react';
import { Cpu } from 'lucide-react';

export interface LatencyBadgeProps {
  latencyMs: number;
  isIdle?: boolean;
  className?: string;
}

export const LatencyBadge: React.FC<LatencyBadgeProps> = ({
  latencyMs,
  isIdle = false,
  className = '',
}) => {
  const displayLatency = isIdle ? '0.0' : latencyMs.toFixed(1);

  return (
    <div
      className={`inline-flex items-center space-x-1.5 px-2.5 py-1 rounded-full bg-slate-950 border border-slate-800 text-[11px] font-mono text-slate-300 ${className}`}
      data-testid="latency-badge"
      title="Client-side CPU WebAssembly execution latency"
    >
      <Cpu className="w-3 h-3 text-indigo-400 flex-shrink-0" />
      <span>{`${displayLatency}ms`}</span>
      <span className="text-slate-600">•</span>
      <span className="text-slate-400">CPU WASM</span>
    </div>
  );
};
