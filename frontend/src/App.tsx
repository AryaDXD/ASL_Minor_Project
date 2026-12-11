import React, { useState, useMemo, useCallback, useEffect, useRef } from 'react';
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
import {
  normalizeFrame,
  extractHandAnchors,
} from './features/normalization';
import { useAlphabetClassifier } from './hooks/useAlphabetClassifier';
import { useFingerspellingBuffer } from './hooks/useFingerspellingBuffer';
import { usePushToSign } from './hooks/usePushToSign';
import { useTokenStream } from './hooks/useTokenStream';
import { useSpeechSynthesis } from './hooks/useSpeechSynthesis';
import { interpretTokens, InterpretClientError } from './features/interpretClient';
import type { InterpretationResult } from './types/interpret';
import {
  DEFAULT_SENSITIVITY_THRESHOLD,
  DEFAULT_VOCAB_CONFIDENCE_THRESHOLD,
  MAX_VOCAB_CONFIDENCE_THRESHOLD,
  MIN_VOCAB_CONFIDENCE_THRESHOLD,
  type RecognitionMode,
} from './types/inference';
import { CameraFeed } from './components/CameraFeed';
import { DeviceSelector } from './components/DeviceSelector';
import { StatusAlerts } from './components/StatusAlerts';
import { SkeletonOverlay } from './components/SkeletonOverlay';
import { LiveAlphabetCard } from './components/LiveAlphabetCard';
import { FingerspellingBuffer } from './components/FingerspellingBuffer';
import { DecoderControls } from './components/DecoderControls';
import { SensitivitySlider } from './components/SensitivitySlider';
import { ModeSwitcher } from './components/ModeSwitcher';
import { PushToSignButton } from './components/PushToSignButton';
import { VocabularyCard } from './components/VocabularyCard';
import { TokenStreamPanel } from './components/TokenStreamPanel';
import { InterpretationPanel } from './components/InterpretationPanel';
import { SignReferenceCard } from './components/SignReferenceCard';
import { UseCasesSection } from './components/UseCasesSection';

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
  const [recognitionMode, setRecognitionMode] = useState<RecognitionMode>('fingerspelling');
  const [threshold, setThreshold] = useState(DEFAULT_SENSITIVITY_THRESHOLD);
  const [vocabThreshold, setVocabThreshold] = useState(DEFAULT_VOCAB_CONFIDENCE_THRESHOLD);
  const [recentGlosses, setRecentGlosses] = useState<string[]>([]);

  // Phase 5: Unified token stream, guardrailed LLM interpretation, and Web Speech TTS
  const tokenStream = useTokenStream();
  const tts = useSpeechSynthesis();
  const [interpretationResult, setInterpretationResult] =
    useState<InterpretationResult | null>(null);
  const [interpretedSnapshotKey, setInterpretedSnapshotKey] =
    useState<string>('');
  const [isInterpreting, setIsInterpreting] = useState<boolean>(false);
  const [interpretError, setInterpretError] = useState<string | null>(null);

  const isInterpretationStale =
    interpretationResult !== null &&
    tokenStream.snapshotKey !== interpretedSnapshotKey;

  const handleThresholdChange = useCallback((nextThreshold: number) => {
    setThreshold((prev) => (Math.abs(nextThreshold - prev) < 1e-4 ? prev : nextThreshold));
  }, []);

  const handleVocabThresholdChange = useCallback((nextThreshold: number) => {
    setVocabThreshold((prev) => (Math.abs(nextThreshold - prev) < 1e-4 ? prev : nextThreshold));
  }, []);

  const handleClearRecentGlosses = useCallback(() => {
    setRecentGlosses([]);
  }, []);

  const toggleSkeleton = useCallback(() => setShowSkeleton((prev) => !prev), []);
  const toggleMirrored = useCallback(() => setIsMirrored((prev) => !prev), []);
  const toggleInspector = useCallback(() => setIsInspectorOpen((prev) => !prev), []);
  const handleStartCamera = useCallback(() => {
    startCamera(selectedDeviceId || undefined);
  }, [startCamera, selectedDeviceId]);

  // Client-side MediaPipe landmark perception hook
  const {
    isReady: isLandmarkerReady,
    isLoading: isLandmarkerLoading,
    error: landmarkerError,
    detectionResult,
  } = useHandLandmarker(videoRef, {
    enabled: cameraStatus === 'active',
  });

  const isStreaming = cameraStatus === 'active';
  const activeDetectionResult = isStreaming ? detectionResult : null;

  // Transform raw MediaPipe detections into structured HandDetection array
  const handDetections = useMemo(() => {
    return toHandDetections(activeDetectionResult);
  }, [activeDetectionResult]);

  // Feed live landmarks into deterministic 128-float normalization pipeline
  const normalizedTensor = useMemo(() => {
    return normalizeFrame(handDetections);
  }, [handDetections]);

  // Extract 8-float wrist anchors for dynamic trajectory velocity and repeat-guard slide checks
  const handAnchors = useMemo(() => {
    return extractHandAnchors(handDetections);
  }, [handDetections]);

  // Real-time ASL alphabet classifier Web Worker hook (static MLP + dynamic J/Z GRU + lazy WLASL100)
  const {
    isReady: isClassifierReady,
    error: classifierError,
    result: alphabetResult,
    vocabReady,
    vocabError,
    vocabResult,
    initVocab,
    classifyClip,
  } = useAlphabetClassifier(normalizedTensor, {
    threshold,
    enabled: isStreaming,
    handAnchors,
    pauseAlphabetInference: recognitionMode === 'vocabulary',
  });

  // Lazy-initialize Vocabulary ONNX model when camera is streaming and Vocabulary mode is active
  useEffect(() => {
    if (isStreaming && isClassifierReady && recognitionMode === 'vocabulary' && !vocabReady) {
      initVocab();
    }
  }, [isStreaming, isClassifierReady, recognitionMode, vocabReady, initVocab]);

  // Append accepted non-Unknown glosses to Recent Recognized Glosses
  const lastAppendedVocabResultRef = useRef<typeof vocabResult>(null);
  useEffect(() => {
    if (
      vocabResult &&
      vocabResult !== lastAppendedVocabResultRef.current &&
      !vocabResult.isUnknown &&
      vocabResult.predictedGloss
    ) {
      lastAppendedVocabResultRef.current = vocabResult;
      const gloss = vocabResult.predictedGloss;
      setRecentGlosses((prev) => [...prev, gloss]);
      tokenStream.appendVocabGloss(gloss, vocabResult.confidence);
    }
  }, [vocabResult, tokenStream.appendVocabGloss]);

  // Push-to-Sign clip recording hook (active only in Vocabulary mode when camera & vocab engine are ready)
  const pushToSign = usePushToSign({
    enabled: isStreaming && recognitionMode === 'vocabulary' && vocabReady,
    normalizedTensor,
    handAnchors,
    confidenceThreshold: vocabThreshold,
    classifyClip,
    vocabResult,
    vocabError,
  });

  const activeVocabResult = pushToSign.localResult ?? vocabResult;

  // Track recent inference FPS across a 1-second rolling timestamp window
  const [currentFps, setCurrentFps] = useState(0);
  const frameTimestampsRef = useRef<number[]>([]);

  useEffect(() => {
    if (!isStreaming) {
      frameTimestampsRef.current = [];
      setCurrentFps(0);
      return;
    }
    if (alphabetResult.isIdle && alphabetResult.latencyMs === 0) {
      return;
    }
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const recent = frameTimestampsRef.current.filter((t) => t >= now - 1000);
    recent.push(now);
    frameTimestampsRef.current = recent;
    setCurrentFps(recent.length);
  }, [isStreaming, alphabetResult]);

  // Stateful sequence decoder and editable fingerspelling buffer (D-09 preserves bufferText on Standby & mode switch)
  const bufferState = useFingerspellingBuffer({
    result: alphabetResult,
    handAnchors,
    isCameraActive: isStreaming,
    isClassifierReady,
    isKeyboardEnabled: recognitionMode === 'fingerspelling',
  });

  const handleStartEditing = useCallback(() => {
    bufferState.setIsEditing(true);
  }, [bufferState]);

  const handleFinishEditing = useCallback(() => {
    bufferState.setIsEditing(false);
  }, [bufferState]);

  const handleAddWord = useCallback(() => {
    tokenStream.addFingerspelledWord(
      bufferState.bufferText,
      bufferState.letterConfidences
    );
  }, [
    tokenStream.addFingerspelledWord,
    bufferState.bufferText,
    bufferState.letterConfidences,
  ]);

  const handleInterpret = useCallback(async () => {
    if (tokenStream.tokens.length === 0 || isInterpreting) {
      return;
    }
    tts.stop();
    setIsInterpreting(true);
    setInterpretError(null);
    const requestSnapshotKey = tokenStream.snapshotKey;
    try {
      const result = await interpretTokens(tokenStream.intermediateRecord);
      setInterpretationResult(result);
      setInterpretedSnapshotKey(requestSnapshotKey);
    } catch (err) {
      if (err instanceof InterpretClientError) {
        setInterpretError(err.message);
      } else {
        setInterpretError(
          'Interpretation Failed: Could not reach the translation backend. Verify the FastAPI server is running and retry.'
        );
      }
    } finally {
      setIsInterpreting(false);
    }
  }, [
    tokenStream.tokens.length,
    tokenStream.snapshotKey,
    tokenStream.intermediateRecord,
    isInterpreting,
    tts.stop,
  ]);

  const handleToggleTts = useCallback(() => {
    if (interpretationResult?.interpretation) {
      tts.toggle(interpretationResult.interpretation);
    }
  }, [interpretationResult, tts.toggle]);

  // Presence flags at index 63 (Left Hand) and 127 (Right Hand)
  const isLeftPresent = normalizedTensor[63] === 1.0;
  const isRightPresent = normalizedTensor[127] === 1.0;

  // Palm normalization denominator d_palm = ||P9 - P0|| from best selected hand anchors
  const leftDPalm = isLeftPresent ? handAnchors[3] : null;
  const rightDPalm = isRightPresent ? handAnchors[7] : null;

  // Origin check: Landmark 0 should be normalized to origin [0.000, 0.000, 0.000]
  const leftOrigin = [normalizedTensor[0], normalizedTensor[1], normalizedTensor[2]];
  const rightOrigin = [normalizedTensor[64], normalizedTensor[65], normalizedTensor[66]];

  // Framing boundary warning: warn when detected landmarks drift close to frame edges (x, y not in [0.05, 0.95])
  const isHandNearEdge = useMemo(() => {
    if (!activeDetectionResult?.landmarks || activeDetectionResult.landmarks.length === 0) {
      return false;
    }
    for (const hand of activeDetectionResult.landmarks) {
      for (const pt of hand) {
        if (pt.x < 0.05 || pt.x > 0.95 || pt.y < 0.05 || pt.y > 0.95) {
          return true;
        }
      }
    }
    return false;
  }, [activeDetectionResult]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      {/* Top Navbar */}
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur px-6 py-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <div className="h-8 w-8 rounded-lg bg-slate-800 border border-slate-700 flex items-center justify-center text-slate-100 text-sm font-semibold">
            ASL
          </div>
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-white">ASL Interpreter</h1>
            <p className="text-sm font-normal text-slate-400">
              Real-Time Fingerspelling &amp; Dynamic Letter Recognition
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Privacy Badge */}
          <div className="flex items-center gap-1 px-2 py-1 rounded-full bg-emerald-950/70 border border-emerald-800/80 text-emerald-400 text-xs font-semibold">
            <ShieldCheck className="w-4 h-4 flex-shrink-0" />
            <span>Zero Video Streaming • On-Device RAM</span>
          </div>

          {/* MediaPipe Landmarker Status Badge */}
          <div
            data-testid="landmarker-status-badge"
            className={`px-2 py-1 rounded-full text-xs font-semibold border ${
              landmarkerError
                ? 'bg-rose-950/60 border-rose-600 text-rose-300'
                : isLandmarkerReady
                  ? 'bg-cyan-950/60 border-cyan-700 text-cyan-300'
                  : isLandmarkerLoading
                    ? 'bg-amber-950/60 border-amber-700 text-amber-300 animate-pulse'
                    : 'bg-slate-800 border-slate-700 text-slate-400'
            }`}
          >
            {landmarkerError
              ? 'Hand Tracker Offline'
              : isLandmarkerReady
                ? 'MediaPipe Ready'
                : 'Loading Model...'}
          </div>

          {/* Camera Status Badge */}
          <div
            className={`px-2 py-1 rounded-full text-xs font-semibold border ${
              cameraStatus === 'active'
                ? 'bg-emerald-950/60 border-emerald-700 text-emerald-300'
                : cameraStatus === 'requesting'
                  ? 'bg-amber-950/60 border-amber-700 text-amber-300 animate-pulse'
                  : cameraStatus === 'error'
                    ? 'bg-rose-950/60 border-rose-600 text-rose-300'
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
      <main className="flex-1 w-full px-4 sm:px-6 lg:px-8 py-4 sm:py-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Camera Feed & Video Controls (7 cols) */}
        <section className="lg:col-span-7 flex flex-col space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
              Webcam Feed &amp; Hand Landmarks
            </h2>
            <div className="flex flex-wrap items-center gap-2">
              {/* Skeleton Overlay Toggle Button */}
              <button
                type="button"
                onClick={toggleSkeleton}
                className={`px-2 py-1 text-xs font-semibold rounded border transition flex items-center gap-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                  showSkeleton
                    ? 'bg-slate-800 hover:bg-slate-700 border-cyan-600/60 text-cyan-300'
                    : 'bg-slate-800 hover:bg-slate-700 border-slate-700 text-slate-400'
                }`}
                title="Toggle Skeleton Overlay"
                aria-label="Toggle Skeleton Overlay"
              >
                {showSkeleton ? (
                  <Eye className="w-4 h-4 text-cyan-400 flex-shrink-0" />
                ) : (
                  <EyeOff className="w-4 h-4 flex-shrink-0" />
                )}
                <span>{showSkeleton ? 'Skeleton On' : 'Skeleton Off'}</span>
              </button>

              {/* Horizontal Mirror Toggle Button */}
              <button
                type="button"
                onClick={toggleMirrored}
                className="px-2 py-1 text-xs font-semibold rounded bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition flex items-center gap-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                title="Toggle Mirrored View"
                aria-label="Toggle Mirrored View"
              >
                <FlipHorizontal className="w-4 h-4 flex-shrink-0" />
                <span>{isMirrored ? 'Mirrored' : 'Unmirrored'}</span>
              </button>

              {cameraStatus === 'active' ? (
                <button
                  type="button"
                  onClick={stopCamera}
                  className="px-2 py-1 text-xs font-semibold rounded bg-rose-600 hover:bg-rose-500 text-white border border-rose-600 transition flex items-center gap-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                >
                  <CameraOff className="w-4 h-4 flex-shrink-0" />
                  <span>Stop Camera Feed</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handleStartCamera}
                  className="px-2 py-1 text-xs font-semibold rounded bg-indigo-600 hover:bg-indigo-500 text-white transition flex items-center gap-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                >
                  <Camera className="w-4 h-4 flex-shrink-0" />
                  <span>Start Camera Feed</span>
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
              onStartCamera={handleStartCamera}
              className="w-full aspect-[4/3] max-w-xl"
            >
              {/* Skeleton Canvas Overlay gated on active streaming so Standby clears landmarks */}
              <SkeletonOverlay
                videoRef={videoRef}
                detectionResult={isStreaming ? detectionResult : null}
                isMirrored={isMirrored}
                visible={showSkeleton && isStreaming}
              />

              {/* Non-blocking Status and Boundary Alert Badges */}
              <StatusAlerts
                status={cameraStatus}
                error={error}
                errorType={errorType}
                landmarkerError={landmarkerError ? landmarkerError.message : null}
                handNearEdge={isHandNearEdge}
              />
            </CameraFeed>
          </div>

          {/* Camera Device Selector & Hardware Controls */}
          <div className="flex flex-wrap items-center justify-between gap-2 px-2 pt-1">
            <DeviceSelector
              devices={devices}
              selectedDeviceId={selectedDeviceId}
              onSelectDevice={switchDevice}
              disabled={cameraStatus === 'requesting'}
            />
          </div>

          <SignReferenceCard mode={recognitionMode} />
        </section>

        {/* Right Column: Mode Switcher, Live Recognition / Vocabulary Stack & Inspector (5 cols) */}
        <section className="lg:col-span-5 flex flex-col space-y-4">
          <ModeSwitcher
            mode={recognitionMode}
            onModeChange={setRecognitionMode}
          />

          {recognitionMode === 'fingerspelling' ? (
            <>
              <LiveAlphabetCard
                result={alphabetResult}
                isReady={isClassifierReady}
                error={classifierError}
                isCameraActive={isStreaming}
                dwellProgress={bufferState.decoderSnapshot.dwellProgress}
                isRepeatGuarded={bufferState.decoderSnapshot.isRepeatGuarded}
                isPaused={bufferState.isPaused}
                fps={currentFps}
              />

              <FingerspellingBuffer
                bufferText={bufferState.bufferText}
                ghostLabel={bufferState.decoderSnapshot.ghostLabel}
                isPaused={bufferState.isPaused}
                isEditing={bufferState.isEditing}
                isClearConfirmOpen={bufferState.isClearConfirmOpen}
                justCommittedPulse={bufferState.justCommittedPulse}
                isClassifierReady={isClassifierReady}
                onBufferTextChange={bufferState.setBufferText}
                onInsertSpace={bufferState.handleInsertSpace}
                onBackspace={bufferState.handleBackspace}
                onRequestClear={bufferState.requestClear}
                onConfirmClear={bufferState.confirmClear}
                onCancelClear={bufferState.cancelClear}
                onTogglePause={bufferState.togglePause}
                onStartEditing={handleStartEditing}
                onFinishEditing={handleFinishEditing}
                onAddWord={handleAddWord}
                isTokenStreamFull={tokenStream.isFull}
              />

              <DecoderControls
                presetId={bufferState.presetId}
                onPresetChange={bufferState.setPresetId}
                soundEnabled={bufferState.soundEnabled}
                onToggleSound={bufferState.toggleSound}
              />

              <SensitivitySlider
                value={threshold}
                onChange={handleThresholdChange}
                disabled={!isClassifierReady}
              />
            </>
          ) : (
            <>
              <PushToSignButton
                status={pushToSign.status}
                frameCount={pushToSign.frameCount}
                disabled={!isStreaming || !vocabReady}
                onStartRecording={pushToSign.startRecording}
                onStopAndClassify={pushToSign.stopAndClassify}
                onCancelRecording={pushToSign.cancelRecording}
              />

              <VocabularyCard
                result={activeVocabResult}
                isCameraActive={isStreaming}
                isVocabReady={vocabReady}
                error={vocabError}
                recentGlosses={recentGlosses}
                onClearGlosses={handleClearRecentGlosses}
              />

              <SensitivitySlider
                id="vocab-sensitivity-slider"
                label="Vocab Sensitivity:"
                min={MIN_VOCAB_CONFIDENCE_THRESHOLD}
                max={MAX_VOCAB_CONFIDENCE_THRESHOLD}
                defaultValue={DEFAULT_VOCAB_CONFIDENCE_THRESHOLD}
                value={vocabThreshold}
                onChange={handleVocabThresholdChange}
                disabled={!vocabReady}
              />
            </>
          )}

          {/* Collapsible Technical Inspector */}
          <div
            className="bg-slate-900 rounded-xl border border-slate-800 overflow-hidden shadow-xl"
            data-testid="normalization-inspector"
          >
            {/* Header toggle */}
            <button
              type="button"
              onClick={toggleInspector}
              className="w-full px-4 py-2 bg-slate-800/60 hover:bg-slate-800/80 transition flex items-center justify-between text-left border-b border-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              aria-expanded={isInspectorOpen}
            >
              <div className="flex items-center gap-2">
                <Activity className="w-4 h-4 text-slate-400 flex-shrink-0" />
                <span className="text-sm font-semibold text-slate-200">
                  Live Normalization Inspector
                </span>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-xs font-semibold px-2 py-1 rounded bg-indigo-950 text-indigo-300 border border-indigo-800 font-mono">
                  128 floats
                </span>
                {isInspectorOpen ? (
                  <ChevronDown className="w-4 h-4 text-slate-400 flex-shrink-0" />
                ) : (
                  <ChevronRight className="w-4 h-4 text-slate-400 flex-shrink-0" />
                )}
              </div>
            </button>

            {/* Inspector body */}
            {isInspectorOpen && (
              <div className="p-4 space-y-4 text-xs">
                {/* Hand Presence Indicators */}
                <div className="space-y-2">
                  <span className="font-semibold text-slate-300 block uppercase tracking-wider text-xs">
                    Hand Presence (Flags at index 63 &amp; 127)
                  </span>
                  <div className="grid grid-cols-2 gap-4">
                    {/* Left Hand Slot */}
                    <div
                      className={`p-2 rounded-lg border flex items-center justify-between ${
                        isLeftPresent
                          ? 'bg-cyan-950/40 border-cyan-800/80 text-cyan-200'
                          : 'bg-slate-950/50 border-slate-800 text-slate-500'
                      }`}
                      data-testid="hand-presence-left"
                    >
                      <div className="flex items-center gap-2">
                        {isLeftPresent ? (
                          <CheckCircle2 className="w-4 h-4 text-cyan-400 flex-shrink-0" />
                        ) : (
                          <Circle className="w-4 h-4 text-slate-600 flex-shrink-0" />
                        )}
                        <span className="font-semibold">Left Hand (Slot 0)</span>
                      </div>
                      <span className="font-mono text-xs font-semibold">
                        {isLeftPresent ? 'Present [1.0]' : 'Absent [0.0]'}
                      </span>
                    </div>

                    {/* Right Hand Slot */}
                    <div
                      className={`p-2 rounded-lg border flex items-center justify-between ${
                        isRightPresent
                          ? 'bg-emerald-950/40 border-emerald-800/80 text-emerald-200'
                          : 'bg-slate-950/50 border-slate-800 text-slate-500'
                      }`}
                      data-testid="hand-presence-right"
                    >
                      <div className="flex items-center gap-2">
                        {isRightPresent ? (
                          <CheckCircle2 className="w-4 h-4 text-emerald-400 flex-shrink-0" />
                        ) : (
                          <Circle className="w-4 h-4 text-slate-600 flex-shrink-0" />
                        )}
                        <span className="font-semibold">Right Hand (Slot 1)</span>
                      </div>
                      <span className="font-mono text-xs font-semibold">
                        {isRightPresent ? 'Present [1.0]' : 'Absent [0.0]'}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Palm Normalization Denominator d_palm */}
                <div className="space-y-2" data-testid="palm-denominator">
                  <span className="font-semibold text-slate-300 block uppercase tracking-wider text-xs">
                    Rigid Palm Denominator (d_palm = ||P9 - P0||)
                  </span>
                  <div className="grid grid-cols-2 gap-4 font-mono">
                    <div className="p-2 rounded bg-slate-950/60 border border-slate-800/80 flex justify-between">
                      <span className="text-slate-400 font-semibold">Left d_palm:</span>
                      <span className={leftDPalm !== null ? 'text-cyan-400 font-semibold' : 'text-slate-600 font-semibold'}>
                        {leftDPalm !== null ? leftDPalm.toFixed(4) : '—'}
                      </span>
                    </div>
                    <div className="p-2 rounded bg-slate-950/60 border border-slate-800/80 flex justify-between">
                      <span className="text-slate-400 font-semibold">Right d_palm:</span>
                      <span className={rightDPalm !== null ? 'text-emerald-400 font-semibold' : 'text-slate-600 font-semibold'}>
                        {rightDPalm !== null ? rightDPalm.toFixed(4) : '—'}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Origin Check (Wrist P0 coordinates) */}
                <div className="space-y-2" data-testid="origin-check">
                  <span className="font-semibold text-slate-300 block uppercase tracking-wider text-xs">
                    Origin Verification (Wrist P0 [x, y, z])
                  </span>
                  <div className="grid grid-cols-2 gap-4 font-mono">
                    <div className="p-2 rounded bg-slate-950/60 border border-slate-800/80 space-y-1">
                      <span className="text-slate-400 block text-xs font-semibold">Left Wrist [0..2]:</span>
                      <span className={isLeftPresent ? 'text-cyan-300 font-semibold block' : 'text-slate-600 font-semibold block'}>
                        [{leftOrigin.map((v) => v.toFixed(3)).join(', ')}]
                      </span>
                    </div>
                    <div className="p-2 rounded bg-slate-950/60 border border-slate-800/80 space-y-1">
                      <span className="text-slate-400 block text-xs font-semibold">Right Wrist [64..66]:</span>
                      <span className={isRightPresent ? 'text-emerald-300 font-semibold block' : 'text-slate-600 font-semibold block'}>
                        [{rightOrigin.map((v) => v.toFixed(3)).join(', ')}]
                      </span>
                    </div>
                  </div>
                </div>

                {/* Feature Vector Contract Reference */}
                <div className="pt-2 border-t border-slate-800/80 space-y-2 text-xs font-semibold text-slate-400">
                  <div className="flex justify-between">
                    <span>Active Tensor Type:</span>
                    <span className="font-mono text-slate-200 font-semibold">Float32Array(128)</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Parity Verification:</span>
                    <span className="font-mono text-emerald-400 font-semibold">&lt; 1e-5 vs Python Reference</span>
                  </div>
                </div>
              </div>
            )}
          </div>
        </section>
      </main>

      {/* Full-Width Token Stream Review & AI Interpretation Workspace */}
      <section
        aria-label="Token Stream Review and AI Interpretation"
        className="w-full px-4 sm:px-6 lg:px-8 pb-6 mt-4 grid grid-cols-1 lg:grid-cols-12 gap-6"
      >
        <div className="lg:col-span-6">
          <TokenStreamPanel
            tokens={tokenStream.tokens}
            intermediateRecord={tokenStream.intermediateRecord}
            isClearConfirmOpen={tokenStream.isClearConfirmOpen}
            onEditToken={tokenStream.editToken}
            onMoveToken={tokenStream.moveToken}
            onDeleteToken={tokenStream.deleteToken}
            onRequestClear={tokenStream.requestClear}
            onConfirmClear={tokenStream.confirmClear}
            onCancelClear={tokenStream.cancelClear}
          />
        </div>

        <div className="lg:col-span-6">
          <InterpretationPanel
            tokenCount={tokenStream.tokens.length}
            result={interpretationResult}
            isLoading={isInterpreting}
            isStale={isInterpretationStale}
            errorMessage={interpretError}
            onInterpret={handleInterpret}
            isTtsSupported={tts.isSupported}
            isSpeaking={tts.isSpeaking}
            speechRate={tts.rate}
            onSpeechRateChange={tts.setRate}
            onToggleTts={handleToggleTts}
          />
        </div>
      </section>

      <UseCasesSection />
    </div>
  );
};

export default App;
