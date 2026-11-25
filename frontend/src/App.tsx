import React, { useState, useMemo, useCallback } from 'react';
import {
  Camera,
  CameraOff,
  ShieldCheck,
  Eye,
  EyeOff,
  FlipHorizontal,
  ChevronDown,
  ChevronRight,
  Activity,
  CheckCircle2,
  Circle,
} from 'lucide-react';
import { useWebcam } from './hooks/useWebcam';
import { useHandLandmarker, toHandDetections } from './hooks/useHandLandmarker';
import { normalizeFrame, computePalmDistance } from './features/normalization';
import { useAlphabetClassifier } from './hooks/useAlphabetClassifier';
import { DEFAULT_SENSITIVITY_THRESHOLD } from './types/inference';
import { CameraFeed } from './components/CameraFeed';
import { DeviceSelector } from './components/DeviceSelector';
import { StatusAlerts } from './components/StatusAlerts';
import { SkeletonOverlay } from './components/SkeletonOverlay';
import { LiveAlphabetCard } from './components/LiveAlphabetCard';
import { SensitivitySlider } from './components/SensitivitySlider';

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
  const [isInspectorOpen, setIsInspectorOpen] = useState(false);
  const [threshold, setThreshold] = useState(DEFAULT_SENSITIVITY_THRESHOLD);

  const handleThresholdChange = useCallback((nextThreshold: number) => {
    setThreshold((prev) => (Math.abs(nextThreshold - prev) < 1e-4 ? prev : nextThreshold));
  }, []);

  const toggleSkeleton = useCallback(() => setShowSkeleton((prev) => !prev), []);
  const toggleMirrored = useCallback(() => setIsMirrored((prev) => !prev), []);
  const toggleInspector = useCallback(() => setIsInspectorOpen((prev) => !prev), []);
  const handleStartCamera = useCallback(() => {
    startCamera(selectedDeviceId || undefined);
  }, [startCamera, selectedDeviceId]);

  // Client-side MediaPipe landmark perception hook (LND-01)
  const {
    isReady: isLandmarkerReady,
    isLoading: isLandmarkerLoading,
    detectionResult,
  } = useHandLandmarker(videoRef, {
    enabled: cameraStatus === 'active',
  });

  // Transform raw MediaPipe detections into structured HandDetection array
  const handDetections = useMemo(() => {
    return toHandDetections(detectionResult);
  }, [detectionResult]);

  // Feed live landmarks into deterministic 128-float normalization pipeline (LND-03, DEP-03)
  const normalizedTensor = useMemo(() => {
    return normalizeFrame(handDetections);
  }, [handDetections]);

  // Real-time ASL alphabet classifier Web Worker hook (ALP-01, ALP-03, DEP-02)
  const isStreaming = cameraStatus === 'active';
  const {
    isReady: isClassifierReady,
    error: classifierError,
    result: alphabetResult,
  } = useAlphabetClassifier(normalizedTensor, {
    threshold,
    enabled: isStreaming,
  });

  // Presence flags at index 63 (Left Hand) and 127 (Right Hand) per D-02, D-03
  const isLeftPresent = normalizedTensor[63] === 1.0;
  const isRightPresent = normalizedTensor[127] === 1.0;

  // Palm normalization denominator d_palm = ||P9 - P0||
  const leftHand = handDetections.find((h) => h.handedness === 'Left');
  const rightHand = handDetections.find((h) => h.handedness === 'Right');

  const leftDPalm = leftHand ? computePalmDistance(leftHand.landmarks[0], leftHand.landmarks[9]) : null;
  const rightDPalm = rightHand ? computePalmDistance(rightHand.landmarks[0], rightHand.landmarks[9]) : null;

  // Origin check: Landmark 0 should be normalized to origin [0.000, 0.000, 0.000]
  const leftOrigin = [normalizedTensor[0], normalizedTensor[1], normalizedTensor[2]];
  const rightOrigin = [normalizedTensor[64], normalizedTensor[65], normalizedTensor[66]];

  // Framing boundary warning: warn when detected landmarks drift close to frame edges (x, y not in [0.05, 0.95])
  const isHandNearEdge = useMemo(() => {
    if (!detectionResult?.landmarks || detectionResult.landmarks.length === 0) {
      return false;
    }
    for (const hand of detectionResult.landmarks) {
      for (const pt of hand) {
        if (pt.x < 0.05 || pt.x > 0.95 || pt.y < 0.05 || pt.y > 0.95) {
          return true;
        }
      }
    }
    return false;
  }, [detectionResult]);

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
            <p className="text-xs text-slate-400">Phase 02: Static Alphabet Modeling & CPU Browser Inference</p>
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
            className={`px-3 py-1 rounded-full text-xs font-medium border ${isLandmarkerReady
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
            className={`px-3 py-1 rounded-full text-xs font-medium border ${cameraStatus === 'active'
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
                onClick={toggleSkeleton}
                className={`px-2.5 py-1 text-xs rounded border transition flex items-center space-x-1.5 ${showSkeleton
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
                onClick={toggleMirrored}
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
                  onClick={handleStartCamera}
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
                videoRef={videoRef}
                detectionResult={detectionResult}
                isMirrored={isMirrored}
                visible={showSkeleton}
              />

              {/* Non-blocking Status and Boundary Alert Badges (CAM-03) */}
              <StatusAlerts
                status={cameraStatus}
                error={error}
                errorType={errorType}
                handNearEdge={isHandNearEdge}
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

        {/* Right Column: Prominent Letter Recognition Card + Collapsible Normalization Inspector (5 cols) */}
        <section className="lg:col-span-5 flex flex-col space-y-4">
          {/* D-07: Live Letter Recognition Card situated prominently at top */}
          <LiveAlphabetCard
            result={alphabetResult}
            isReady={isClassifierReady}
            error={classifierError}
            isCameraActive={cameraStatus === 'active'}
          />

          {/* D-04: Sensitivity Slider Control */}
          <SensitivitySlider
            value={threshold}
            onChange={handleThresholdChange}
            disabled={!isClassifierReady}
          />

          {/* D-07: Collapsible Technical Inspector beneath recognition card */}
          <div
            className="bg-slate-900 rounded-xl border border-slate-800 overflow-hidden shadow-xl"
            data-testid="normalization-inspector"
          >
            {/* Header toggle */}
            <button
              type="button"
              onClick={toggleInspector}
              className="w-full px-5 py-3.5 bg-slate-850/80 hover:bg-slate-800/80 transition flex items-center justify-between text-left border-b border-slate-800"
              aria-expanded={isInspectorOpen}
            >
              <div className="flex items-center space-x-2.5">
                <Activity className="w-4 h-4 text-indigo-400" />
                <span className="text-sm font-semibold text-slate-200">Live Normalization Inspector</span>
              </div>
              <div className="flex items-center space-x-2">
                <span className="text-xs px-2 py-0.5 rounded bg-indigo-950 text-indigo-300 border border-indigo-800 font-mono">
                  128 floats
                </span>
                {isInspectorOpen ? (
                  <ChevronDown className="w-4 h-4 text-slate-400" />
                ) : (
                  <ChevronRight className="w-4 h-4 text-slate-400" />
                )}
              </div>
            </button>

            {/* Inspector body */}
            {isInspectorOpen && (
              <div className="p-5 space-y-4 text-xs">
                {/* Hand Presence Indicators */}
                <div className="space-y-2">
                  <span className="font-semibold text-slate-300 block uppercase tracking-wider text-[11px]">
                    Hand Presence (Flags at index 63 & 127)
                  </span>
                  <div className="grid grid-cols-2 gap-3">
                    {/* Left Hand Slot */}
                    <div
                      className={`p-3 rounded-lg border flex items-center justify-between ${isLeftPresent
                        ? 'bg-cyan-950/40 border-cyan-800/80 text-cyan-200'
                        : 'bg-slate-950/50 border-slate-800 text-slate-500'
                        }`}
                      data-testid="hand-presence-left"
                    >
                      <div className="flex items-center space-x-2">
                        {isLeftPresent ? (
                          <CheckCircle2 className="w-4 h-4 text-cyan-400" />
                        ) : (
                          <Circle className="w-4 h-4 text-slate-600" />
                        )}
                        <span className="font-medium">Left Hand (Slot 0)</span>
                      </div>
                      <span className="font-mono text-xs font-bold">
                        {isLeftPresent ? 'Present [1.0]' : 'Absent [0.0]'}
                      </span>
                    </div>

                    {/* Right Hand Slot */}
                    <div
                      className={`p-3 rounded-lg border flex items-center justify-between ${isRightPresent
                        ? 'bg-emerald-950/40 border-emerald-800/80 text-emerald-200'
                        : 'bg-slate-950/50 border-slate-800 text-slate-500'
                        }`}
                      data-testid="hand-presence-right"
                    >
                      <div className="flex items-center space-x-2">
                        {isRightPresent ? (
                          <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                        ) : (
                          <Circle className="w-4 h-4 text-slate-600" />
                        )}
                        <span className="font-medium">Right Hand (Slot 1)</span>
                      </div>
                      <span className="font-mono text-xs font-bold">
                        {isRightPresent ? 'Present [1.0]' : 'Absent [0.0]'}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Palm Normalization Denominator d_palm */}
                <div className="space-y-2" data-testid="palm-denominator">
                  <span className="font-semibold text-slate-300 block uppercase tracking-wider text-[11px]">
                    Rigid Palm Denominator (d_palm = ||P9 - P0||)
                  </span>
                  <div className="grid grid-cols-2 gap-3 font-mono">
                    <div className="p-2.5 rounded bg-slate-950/60 border border-slate-800/80 flex justify-between">
                      <span className="text-slate-400">Left d_palm:</span>
                      <span className={leftDPalm !== null ? 'text-cyan-400 font-bold' : 'text-slate-600'}>
                        {leftDPalm !== null ? leftDPalm.toFixed(4) : '—'}
                      </span>
                    </div>
                    <div className="p-2.5 rounded bg-slate-950/60 border border-slate-800/80 flex justify-between">
                      <span className="text-slate-400">Right d_palm:</span>
                      <span className={rightDPalm !== null ? 'text-emerald-400 font-bold' : 'text-slate-600'}>
                        {rightDPalm !== null ? rightDPalm.toFixed(4) : '—'}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Origin Check (Wrist P0 coordinates) */}
                <div className="space-y-2" data-testid="origin-check">
                  <span className="font-semibold text-slate-300 block uppercase tracking-wider text-[11px]">
                    Origin Verification (Wrist P0 [x, y, z])
                  </span>
                  <div className="grid grid-cols-2 gap-3 font-mono">
                    <div className="p-2.5 rounded bg-slate-950/60 border border-slate-800/80 space-y-1">
                      <span className="text-slate-400 block text-[10px]">Left Wrist [0..2]:</span>
                      <span className={isLeftPresent ? 'text-cyan-300 font-bold block' : 'text-slate-600 block'}>
                        [{leftOrigin.map((v) => v.toFixed(3)).join(', ')}]
                      </span>
                    </div>
                    <div className="p-2.5 rounded bg-slate-950/60 border border-slate-800/80 space-y-1">
                      <span className="text-slate-400 block text-[10px]">Right Wrist [64..66]:</span>
                      <span className={isRightPresent ? 'text-emerald-300 font-bold block' : 'text-slate-600 block'}>
                        [{rightOrigin.map((v) => v.toFixed(3)).join(', ')}]
                      </span>
                    </div>
                  </div>
                </div>

                {/* Feature Vector Contract Reference */}
                <div className="pt-2 border-t border-slate-800/80 space-y-1.5 text-[11px] text-slate-400">
                  <div className="flex justify-between">
                    <span>Active Tensor Type:</span>
                    <span className="font-mono text-indigo-300">Float32Array(128)</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Parity Verification:</span>
                    <span className="font-mono text-emerald-400">&lt; 1e-5 vs Python Reference</span>
                  </div>
                </div>
              </div>
            )}
          </div>
        </section>
      </main>
    </div>
  );
};

export default App;
