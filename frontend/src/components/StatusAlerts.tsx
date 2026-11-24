import React from 'react';
import { AlertCircle, AlertTriangle, VideoOff, Info } from 'lucide-react';
import type { CameraStatus, CameraErrorType } from '../hooks/useWebcam';

export interface StatusAlertsProps {
  status: CameraStatus;
  error: string | null;
  errorType: CameraErrorType | null;
  handNearEdge?: boolean;
  className?: string;
}

export const StatusAlerts: React.FC<StatusAlertsProps> = ({
  status,
  error,
  errorType,
  handNearEdge = false,
  className = '',
}) => {
  if (status === 'active' && !handNearEdge) {
    return null;
  }

  return (
    <div
      className={`status-alerts-container pointer-events-none absolute inset-x-0 top-3 flex flex-col items-center space-y-2 z-20 px-4 ${className}`}
      data-testid="status-alerts"
      role="status"
      aria-live="polite"
    >
      {/* Hand framing boundary warning */}
      {status === 'active' && handNearEdge && (
        <div
          className="flex items-center space-x-2 px-3.5 py-1.5 rounded-full bg-amber-500/90 text-slate-950 font-medium text-xs shadow-lg backdrop-blur border border-amber-300 pointer-events-auto transition"
          data-testid="alert-hand-boundary"
        >
          <AlertTriangle className="w-4 h-4 text-slate-950 flex-shrink-0" />
          <span>Hand near frame edge — keep hands centered for recognition</span>
        </div>
      )}

      {/* Permission Denied (NotAllowedError) */}
      {status === 'error' && errorType === 'NotAllowedError' && (
        <div
          className="flex items-center space-x-2.5 px-4 py-2 rounded-xl bg-rose-950/90 text-rose-200 border border-rose-700/80 shadow-xl backdrop-blur text-xs pointer-events-auto max-w-md text-center"
          data-testid="alert-permission-denied"
        >
          <AlertCircle className="w-4 h-4 text-rose-400 flex-shrink-0" />
          <span>Camera permission denied. Please enable camera access in browser settings.</span>
        </div>
      )}

      {/* Disconnected / Not Found (NotFoundError) */}
      {status === 'error' && errorType === 'NotFoundError' && (
        <div
          className="flex items-center space-x-2.5 px-4 py-2 rounded-xl bg-rose-950/90 text-rose-200 border border-rose-700/80 shadow-xl backdrop-blur text-xs pointer-events-auto max-w-md text-center"
          data-testid="alert-disconnected"
        >
          <VideoOff className="w-4 h-4 text-rose-400 flex-shrink-0" />
          <span>Camera disconnected. Please reconnect your video device.</span>
        </div>
      )}

      {/* General error fallback */}
      {status === 'error' && errorType !== 'NotAllowedError' && errorType !== 'NotFoundError' && (
        <div
          className="flex items-center space-x-2.5 px-4 py-2 rounded-xl bg-rose-950/90 text-rose-200 border border-rose-700/80 shadow-xl backdrop-blur text-xs pointer-events-auto max-w-md text-center"
          data-testid="alert-general-error"
        >
          <AlertCircle className="w-4 h-4 text-rose-400 flex-shrink-0" />
          <span>{error || 'Unable to access camera.'}</span>
        </div>
      )}

      {/* Camera connecting / requesting */}
      {status === 'requesting' && (
        <div
          className="flex items-center space-x-2 px-3.5 py-1.5 rounded-full bg-slate-900/90 text-slate-300 border border-slate-700 shadow-md backdrop-blur text-xs pointer-events-auto"
          data-testid="alert-requesting"
        >
          <Info className="w-3.5 h-3.5 text-indigo-400" />
          <span>Requesting camera access...</span>
        </div>
      )}
    </div>
  );
};
