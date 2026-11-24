import { useEffect, useRef, useState, useCallback } from 'react';
import {
  FilesetResolver,
  HandLandmarker,
  type HandLandmarkerResult,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import type { HandDetection, LandmarkPoint, Handedness } from '../types/landmarks';

export interface UseHandLandmarkerOptions {
  wasmPath?: string;
  modelAssetPath?: string;
  enabled?: boolean;
  numHands?: number;
  minHandDetectionConfidence?: number;
  minHandPresenceConfidence?: number;
  minTrackingConfidence?: number;
  onResults?: (result: HandLandmarkerResult) => void;
}

export interface UseHandLandmarkerReturn {
  isReady: boolean;
  isLoading: boolean;
  error: Error | null;
  detectionResult: HandLandmarkerResult | null;
  landmarker: HandLandmarker | null;
  startTracking: () => void;
  stopTracking: () => void;
  processFrame: () => void;
}

/**
 * Converts MediaPipe HandLandmarkerResult into normalized HandDetection array
 * compatible with the 128-float normalization pipeline.
 */
export function toHandDetections(result: HandLandmarkerResult | null): HandDetection[] {
  if (!result || !result.landmarks || result.landmarks.length === 0) {
    return [];
  }

  const detections: HandDetection[] = [];
  for (let i = 0; i < result.landmarks.length; i++) {
    const landmarks = result.landmarks[i];
    if (!landmarks || landmarks.length !== 21) continue;

    // MediaPipe provides handedness categories per detected hand
    const handednessCategory = result.handedness?.[i]?.[0];
    const categoryName = handednessCategory?.categoryName;
    const handedness: Handedness = categoryName === 'Right' ? 'Right' : 'Left';
    const score = handednessCategory?.score ?? 1.0;

    const points: LandmarkPoint[] = landmarks.map((lm: NormalizedLandmark) => ({
      x: lm.x,
      y: lm.y,
      z: lm.z,
    }));

    detections.push({
      landmarks: points,
      handedness,
      score,
    });
  }

  return detections;
}

/**
 * React hook managing Google MediaPipe Tasks Vision JS HandLandmarker lifecycle.
 * Mitigates T-01-06 (pinned local model bundle) and T-01-07 (clean landmarker.close() on unmount).
 */
export function useHandLandmarker(
  videoRef?: React.RefObject<HTMLVideoElement> | null,
  options: UseHandLandmarkerOptions = {}
): UseHandLandmarkerReturn {
  const {
    wasmPath = '/wasm',
    modelAssetPath = '/models/hand_landmarker.task',
    enabled = true,
    numHands = 2,
    minHandDetectionConfidence = 0.5,
    minHandPresenceConfidence = 0.5,
    minTrackingConfidence = 0.5,
    onResults,
  } = options;

  const [isReady, setIsReady] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<Error | null>(null);
  const [detectionResult, setDetectionResult] = useState<HandLandmarkerResult | null>(null);

  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const lastTimestampRef = useRef<number>(-1);
  const frameCallbackIdRef = useRef<number | null>(null);
  const isMountedRef = useRef<boolean>(true);
  const isTrackingActiveRef = useRef<boolean>(false);

  // Initialize HandLandmarker on mount
  useEffect(() => {
    isMountedRef.current = true;
    setIsLoading(true);
    setError(null);

    async function initializeLandmarker() {
      try {
        let vision;
        try {
          vision = await FilesetResolver.forVisionTasks(wasmPath);
        } catch {
          // Fallback to static CDN if local WASM path resolution fails
          vision = await FilesetResolver.forVisionTasks(
            'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
          );
        }

        if (!isMountedRef.current) return;

        const landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath,
            delegate: 'CPU', // Reliable across all client laptop CPUs
          },
          runningMode: 'VIDEO',
          numHands,
          minHandDetectionConfidence,
          minHandPresenceConfidence,
          minTrackingConfidence,
        });

        if (!isMountedRef.current) {
          landmarker.close();
          return;
        }

        landmarkerRef.current = landmarker;
        setIsReady(true);
        setIsLoading(false);
      } catch (err) {
        if (!isMountedRef.current) return;
        const initError = err instanceof Error ? err : new Error(String(err));
        setError(initError);
        setIsLoading(false);
      }
    }

    initializeLandmarker();

    return () => {
      isMountedRef.current = false;
      isTrackingActiveRef.current = false;

      // Cancel any pending video frame callbacks
      if (frameCallbackIdRef.current !== null && videoRef?.current) {
        const video = videoRef.current;
        if (typeof video.cancelVideoFrameCallback === 'function') {
          video.cancelVideoFrameCallback(frameCallbackIdRef.current);
        } else if (typeof cancelAnimationFrame === 'function') {
          cancelAnimationFrame(frameCallbackIdRef.current);
        }
        frameCallbackIdRef.current = null;
      }

      // Explicitly close landmarker to free WASM memory buffers (mitigating T-01-07)
      if (landmarkerRef.current) {
        try {
          landmarkerRef.current.close();
        } catch {
          // Ignore close error on unmount
        }
        landmarkerRef.current = null;
      }
    };
  }, [
    wasmPath,
    modelAssetPath,
    numHands,
    minHandDetectionConfidence,
    minHandPresenceConfidence,
    minTrackingConfidence,
  ]);

  // Frame processing function
  const processFrame = useCallback(() => {
    const video = videoRef?.current;
    const landmarker = landmarkerRef.current;

    if (!video || !landmarker || !isMountedRef.current || !isTrackingActiveRef.current) {
      return;
    }

    // Only process frames when video has sufficient pixel data loaded
    if (video.readyState >= 2) {
      // Guard against non-monotonic timestamps causing MediaPipe crashes
      let now = typeof performance !== 'undefined' ? performance.now() : Date.now();
      if (now <= lastTimestampRef.current) {
        now = lastTimestampRef.current + 1;
      }
      lastTimestampRef.current = now;

      try {
        const result = landmarker.detectForVideo(video, now);
        if (isMountedRef.current) {
          setDetectionResult(result);
          if (onResults) {
            onResults(result);
          }
        }
      } catch (detectionErr) {
        console.warn('MediaPipe detectForVideo error:', detectionErr);
      }
    }

    // Re-schedule next frame presentation
    if (isMountedRef.current && isTrackingActiveRef.current) {
      if (typeof video.requestVideoFrameCallback === 'function') {
        frameCallbackIdRef.current = video.requestVideoFrameCallback(processFrame);
      } else if (typeof requestAnimationFrame === 'function') {
        frameCallbackIdRef.current = requestAnimationFrame(processFrame);
      }
    }
  }, [videoRef, onResults]);

  const startTracking = useCallback(() => {
    if (!isTrackingActiveRef.current) {
      isTrackingActiveRef.current = true;
      processFrame();
    }
  }, [processFrame]);

  const stopTracking = useCallback(() => {
    isTrackingActiveRef.current = false;
    if (frameCallbackIdRef.current !== null && videoRef?.current) {
      const video = videoRef.current;
      if (typeof video.cancelVideoFrameCallback === 'function') {
        video.cancelVideoFrameCallback(frameCallbackIdRef.current);
      } else if (typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(frameCallbackIdRef.current);
      }
      frameCallbackIdRef.current = null;
    }
  }, [videoRef]);

  // Auto-start tracking if enabled and landmarker is ready
  useEffect(() => {
    if (enabled && isReady) {
      startTracking();
    } else if (!enabled) {
      stopTracking();
    }

    return () => {
      stopTracking();
    };
  }, [enabled, isReady, startTracking, stopTracking]);

  return {
    isReady,
    isLoading,
    error,
    detectionResult,
    landmarker: landmarkerRef.current,
    startTracking,
    stopTracking,
    processFrame,
  };
}
