import React, { useState } from 'react';
import { Camera, CameraOff, ShieldCheck, Eye, EyeOff, FlipHorizontal } from 'lucide-react';
import { useWebcam } from './hooks/useWebcam';
import { useHandLandmarker } from './hooks/useHandLandmarker';
import { CameraFeed } from './components/CameraFeed';
import { DeviceSelector } from './components/DeviceSelector';
import { StatusAlerts } from './components/StatusAlerts';
import { SkeletonOverlay } from './components/SkeletonOverlay';

export const App: React.FC = () => {
  const {
    stream,
    videoRef,
    cameraStatus,
    error,
    errorType,
    devices,
    selectedDeviceId,
    startCamera,
    stopCamera,
    switchDevice,
  } = useWebcam({ autoStart: true });

  const [isMirrored, setIsMirrored] = useState(true);
  const [showSkeleton, setShowSkeleton] = useState(true);

  // Client-side MediaPipe landmark perception hook (LND-01)
  const {
    isReady: isLandmarkerReady,
    isLoading: isLandmarkerLoading,
    detectionResult,
  } = useHandLandmarker(videoRef, {
    enabled: cameraStatus === 'active',
  });

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      {/* Top Navbar */}
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur px-6 py-4 flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className="h-9 w-9 rounded-lg bg-indigo-600 flex items-center justify-center text-white font-bold shadow-lg shadow-indigo-500/30">
            ASL
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight text-white">ASL Interpreter</h1>
            <p className="text-xs text-slate-400">Phase 01: Perception & Normalization Pipeline</p>
          </div>
        </div>

        <div className="flex items-center space-x-4">
          {/* Privacy Badge (DEP-03) */}
          <div className="flex items-center space-x-1.5 px-3 py-1 rounded-full bg-emerald-950/70 border border-emerald-800/80 text-emerald-400 text-xs font-medium">
            <ShieldCheck className="w-3.5 h-3.5" />
            <span>Zero Video Streaming • On-Device RAM</span>
          </div>

          {/* MediaPipe Landmarker Status Badge */}
          <div
            className={`px-3 py-1 rounded-full text-xs font-medium border ${
              isLandmarkerReady
                ? 'bg-cyan-950/60 border-cyan-700 text-cyan-300'
                : isLandmarkerLoading
                ? 'bg-amber-950/60 border-amber-700 text-amber-300 animate-pulse'
                : 'bg-slate-800 border-slate-700 text-slate-400'
            }`}
          >
            {isLandmarkerReady ? 'MediaPipe Ready' : 'Loading Model...'}
          </div>

          {/* Camera Status Badge */}
          <div
            className={`px-3 py-1 rounded-full text-xs font-medium border ${
              cameraStatus === 'active'
                ? 'bg-emerald-950/60 border-emerald-700 text-emerald-300'
                : cameraStatus === 'requesting'
                ? 'bg-amber-950/60 border-amber-700 text-amber-300 animate-pulse'
                : cameraStatus === 'error'
                ? 'bg-rose-950/60 border-rose-700 text-rose-300'
                : 'bg-slate-800 border-slate-700 text-slate-300'
            }`}
          >
            {cameraStatus === 'active' && 'Camera Live'}
            {cameraStatus === 'requesting' && 'Connecting Camera...'}
            {cameraStatus === 'error' && 'Camera Offline'}
            {cameraStatus === 'idle' && 'Camera Idle'}
          </div>
        </div>
      </header>

      {/* Main Responsive Grid */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Camera Feed & Video Controls (7 cols) */}
        <section className="lg:col-span-7 flex flex-col space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
              Webcam Ingestion & Skeleton (LND-02)
            </h2>
            <div className="flex items-center space-x-2">
              {/* Skeleton Overlay Toggle Button (LND-02) */}
              <button
                type="button"
                onClick={() => setShowSkeleton(!showSkeleton)}
                className={`px-2.5 py-1 text-xs rounded border transition flex items-center space-x-1.5 ${
                  showSkeleton
                    ? 'bg-indigo-950/80 hover:bg-indigo-900 border-indigo-700 text-indigo-300'
                    : 'bg-slate-800 hover:bg-slate-700 border-slate-700 text-slate-400'
                }`}
                title={showSkeleton ? 'Hide skeleton overlay' : 'Show skeleton overlay'}
                aria-label="Toggle skeleton overlay"
              >
                {showSkeleton ? <Eye className="w-3.5 h-3.5 text-cyan-400" /> : <EyeOff className="w-3.5 h-3.5" />}
                <span>{showSkeleton ? 'Skeleton On' : 'Skeleton Off'}</span>
              </button>

              {/* Horizontal Mirror Toggle Button */}
              <button
                type="button"
                onClick={() => setIsMirrored(!isMirrored)}
                className="px-2.5 py-1 text-xs rounded bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition flex items-center space-x-1.5"
                title="Toggle horizontal mirror"
                aria-label="Toggle horizontal mirror"
              >
                <FlipHorizontal className="w-3.5 h-3.5" />
                <span>{isMirrored ? 'Mirrored' : 'Unmirrored'}</span>
              </button>

              {cameraStatus === 'active' ? (
                <button
                  type="button"
                  onClick={stopCamera}
                  className="px-3 py-1 text-xs rounded bg-rose-900/60 hover:bg-rose-800 text-rose-200 border border-rose-700 transition flex items-center space-x-1.5"
                >
                  <CameraOff className="w-3.5 h-3.5" />
                  <span>Stop Feed</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => startCamera(selectedDeviceId || undefined)}
                  className="px-3 py-1 text-xs rounded bg-indigo-600 hover:bg-indigo-500 text-white font-medium transition flex items-center space-x-1.5 shadow-md shadow-indigo-600/30"
                >
                  <Camera className="w-3.5 h-3.5" />
                  <span>Start Feed</span>
                </button>
              )}
            </div>
          </div>

          {/* Camera Feed Viewport with Skeleton Canvas Overlay */}
          <div className="w-full flex justify-center bg-slate-900/50 p-2 rounded-2xl border border-slate-800/80">
            <CameraFeed
              stream={stream}
              videoRef={videoRef}
              isMirrored={isMirrored}
              className="w-full aspect-[4/3] max-w-xl"
            >
              {/* Skeleton Canvas Overlay (LND-02) */}
              <SkeletonOverlay
                detectionResult={detectionResult}
                isMirrored={isMirrored}
                visible={showSkeleton}
              />

              <StatusAlerts
                status={cameraStatus}
                error={error}
                errorType={errorType}
              />
            </CameraFeed>
          </div>

          {/* Camera Device Selector & Hardware Controls (CAM-02) */}
          <div className="flex items-center justify-between px-2 pt-1">
            <DeviceSelector
              devices={devices}
              selectedDeviceId={selectedDeviceId}
              onSelectDevice={switchDevice}
              disabled={cameraStatus === 'requesting'}
            />
          </div>
        </section>

        {/* Right Column: Perception & Pipeline Inspector (5 cols) */}
        <section className="lg:col-span-5 flex flex-col space-y-4">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
            Perception & Parity Status
          </h2>

          <div className="bg-slate-900 rounded-xl p-5 border border-slate-800 flex flex-col space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <span className="text-sm font-medium text-slate-300">Feature Vector Contract</span>
              <span className="text-xs px-2 py-0.5 rounded bg-indigo-950 text-indigo-300 border border-indigo-800 font-mono">
                128 floats
              </span>
            </div>

            <div className="space-y-2 text-xs text-slate-400">
              <div className="flex justify-between">
                <span>Slot 0 (Left Hand):</span>
                <span className="font-mono text-slate-300">Indices 0..63 (63 coords + presence)</span>
              </div>
              <div className="flex justify-between">
                <span>Slot 1 (Right Hand):</span>
                <span className="font-mono text-slate-300">Indices 64..127 (63 coords + presence)</span>
              </div>
              <div className="flex justify-between">
                <span>Scale Denominator:</span>
                <span className="font-mono text-slate-300">Rigid Palm ||P9 - P0|| (d_palm)</span>
              </div>
              <div className="flex justify-between">
                <span>Parity Tolerance:</span>
                <span className="font-mono text-emerald-400">&lt; 1e-5 (Verified in Plan 01)</span>
              </div>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
};

export default App;
