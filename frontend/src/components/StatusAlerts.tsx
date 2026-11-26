import React from 'react';
import { AlertCircle, AlertTriangle, VideoOff, Info } from 'lucide-react';
import type { CameraStatus, CameraErrorType } from '../hooks/useWebcam';

export interface StatusAlertsProps {
  status: CameraStatus;
  error: string | null;
  errorType: CameraErrorType | null;
  landmarkerError?: string | null;
  handNearEdge?: boolean;
  className?: string;
}

export const StatusAlerts: React.FC<StatusAlertsProps> = ({
  status,
  error,
  errorType,
  landmarkerError = null,
  handNearEdge = false,
  className = '',
}) => {
  if (status === 'active' && !handNearEdge && !landmarkerError) {
    return null;
  }

  return (
    <div
      className={`status-alerts-container pointer-events-none absolute inset-x-0 top-4 flex flex-col items-center gap-2 z-20 px-4 ${className}`}
      data-testid="status-alerts"
      role="status"
      aria-live="polite"
    >
      {/* MediaPipe Hand Landmarker offline / init error (T-03-11: sanitized copy) */}
      {landmarkerError && (
        <div
          className="flex items-center gap-2 px-4 py-2 rounded-xl border border-rose-600 bg-rose-950/90 text-rose-200 text-xs font-semibold shadow-xl backdrop-blur pointer-events-auto max-w-md text-center break-words"
          data-testid="alert-landmarker-error"
        >
          <AlertCircle className="w-4 h-4 text-rose-400 flex-shrink-0" />
          <span>
            Hand Tracker Offline: MediaPipe landmark model failed to load. Verify local /models/hand_landmarker.task asset and reload page.
          </span>
        </div>
      )}

      {/* Hand framing boundary warning */}
      {status === 'active' && handNearEdge && (
        <div
          className="flex items-center gap-2 px-4 py-2 rounded-full bg-amber-500/90 text-slate-950 font-semibold text-xs shadow-lg backdrop-blur border border-amber-300 pointer-events-auto transition break-words"
          data-testid="alert-hand-boundary"
        >
          <AlertTriangle className="w-4 h-4 text-slate-950 flex-shrink-0" />
          <span>Hand near frame edge — keep hands centered for recognition</span>
        </div>
      )}

      {/* Permission Denied (NotAllowedError) */}
      {status === 'error' && errorType === 'NotAllowedError' && (
        <div
          className="flex items-center gap-2 px-4 py-2 rounded-xl bg-rose-950/90 text-rose-200 border border-rose-600 shadow-xl backdrop-blur text-xs font-semibold pointer-events-auto max-w-md text-center break-words"
          data-testid="alert-permission-denied"
        >
          <AlertCircle className="w-4 h-4 text-rose-400 flex-shrink-0" />
          <span>
            Camera Access Denied: Enable webcam permissions in your browser address bar and click Start Camera Feed.
          </span>
        </div>
      )}

      {/* Disconnected / Not Found (NotFoundError) */}
      {status === 'error' && errorType === 'NotFoundError' && (
        <div
          className="flex items-center gap-2 px-4 py-2 rounded-xl bg-rose-950/90 text-rose-200 border border-rose-600 shadow-xl backdrop-blur text-xs font-semibold pointer-events-auto max-w-md text-center break-words"
          data-testid="alert-disconnected"
        >
          <VideoOff className="w-4 h-4 text-rose-400 flex-shrink-0" />
          <span>
            Camera Disconnected: Reconnect your video device and select it from the camera menu.
          </span>
        </div>
      )}

      {/* General error fallback */}
      {status === 'error' && errorType !== 'NotAllowedError' && errorType !== 'NotFoundError' && (
        <div
          className="flex items-center gap-2 px-4 py-2 rounded-xl bg-rose-950/90 text-rose-200 border border-rose-600 shadow-xl backdrop-blur text-xs font-semibold pointer-events-auto max-w-md text-center break-words"
          data-testid="alert-general-error"
        >
          <AlertCircle className="w-4 h-4 text-rose-400 flex-shrink-0" />
          <span>{error || 'Unable to access camera.'}</span>
        </div>
      )}

      {/* Camera connecting / requesting */}
      {status === 'requesting' && (
        <div
          className="flex items-center gap-2 px-4 py-2 rounded-full bg-slate-900/90 text-slate-300 border border-slate-700 shadow-md backdrop-blur text-xs font-semibold pointer-events-auto break-words"
          data-testid="alert-requesting"
        >
          <Info className="w-4 h-4 text-slate-400 flex-shrink-0" />
          <span>Requesting camera access...</span>
        </div>
      )}
    </div>
  );
};
