import { useState, useEffect, useRef, useCallback } from 'react';

export type CameraStatus = 'idle' | 'requesting' | 'active' | 'error';
export type CameraErrorType = 'NotAllowedError' | 'NotFoundError' | 'NotReadableError' | 'OverconstrainedError' | 'Unknown';

export interface UseWebcamOptions {
  autoStart?: boolean;
  idealWidth?: number;
  idealHeight?: number;
  idealFrameRate?: number;
}

export interface UseWebcamReturn {
  stream: MediaStream | null;
  videoRef: React.RefObject<HTMLVideoElement>;
  cameraStatus: CameraStatus;
  error: string | null;
  errorType: CameraErrorType | null;
  devices: MediaDeviceInfo[];
  selectedDeviceId: string | null;
  startCamera: (deviceId?: string) => Promise<void>;
  stopCamera: () => void;
  switchDevice: (deviceId: string) => Promise<void>;
  enumerateDevices: () => Promise<void>;
}

export function useWebcam(options: UseWebcamOptions = {}): UseWebcamReturn {
  const {
    autoStart = true,
    idealWidth = 640,
    idealHeight = 480,
    idealFrameRate = 30,
  } = options;

  const [stream, setStream] = useState<MediaStream | null>(null);
  const [cameraStatus, setCameraStatus] = useState<CameraStatus>('idle');
  const [error, setError] = useState<string | null>(null);
  const [errorType, setErrorType] = useState<CameraErrorType | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement>(null);
  const activeStreamRef = useRef<MediaStream | null>(null);
  const isSwitchingRef = useRef<boolean>(false);
  const isMountedRef = useRef<boolean>(true);
  const requestIdRef = useRef<number>(0);

  // Stop active stream helper
  const stopTracks = useCallback(() => {
    if (activeStreamRef.current) {
      activeStreamRef.current.getTracks().forEach((track) => {
        track.stop();
      });
      activeStreamRef.current = null;
    }
  }, []);

  // Enumerate video input devices
  const enumerateDevices = useCallback(async () => {
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.enumerateDevices) {
      return;
    }
    try {
      const allDevices = await navigator.mediaDevices.enumerateDevices();
      const videoDevices = allDevices.filter((d) => d.kind === 'videoinput');
      setDevices(videoDevices);
    } catch (err) {
      console.warn('Failed to enumerate media devices:', err);
    }
  }, []);

  // Start camera with optional target deviceId
  const startCamera = useCallback(
    async (deviceId?: string) => {
      if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
        setCameraStatus('error');
        setError('MediaDevices API is not supported in this browser.');
        setErrorType('Unknown');
        return;
      }

      // Guard against rapid concurrent switching (T-01-05)
      if (isSwitchingRef.current) {
        return;
      }
      isSwitchingRef.current = true;
      const requestId = ++requestIdRef.current;

      setCameraStatus('requesting');
      setError(null);
      setErrorType(null);

      // Cleanly stop existing stream before requesting new hardware
      stopTracks();

      const constraints: MediaStreamConstraints = {
        video: {
          width: { ideal: idealWidth },
          height: { ideal: idealHeight },
          frameRate: { ideal: idealFrameRate },
          ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
        },
        audio: false,
      };

      try {
        const mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
        if (!isMountedRef.current || requestId !== requestIdRef.current) {
          mediaStream.getTracks().forEach((track) => track.stop());
          return;
        }
        activeStreamRef.current = mediaStream;
        setStream(mediaStream);
        setCameraStatus('active');

        // Extract active device ID
        const videoTrack = mediaStream.getVideoTracks()[0];
        if (videoTrack) {
          const settings = videoTrack.getSettings();
          if (settings.deviceId) {
            setSelectedDeviceId(settings.deviceId);
          } else if (deviceId) {
            setSelectedDeviceId(deviceId);
          }

          // Handle hardware disconnection during active streaming
          videoTrack.onended = () => {
            setCameraStatus('error');
            setError('Camera disconnected. Please reconnect your video device.');
            setErrorType('NotFoundError');
            setStream(null);
            activeStreamRef.current = null;
          };
        }

        // Bind to video ref if available
        if (videoRef.current) {
          videoRef.current.srcObject = mediaStream;
        }

        // Refresh devices to capture device labels now that permission is granted
        await enumerateDevices();
      } catch (err: any) {
        if (!isMountedRef.current || requestId !== requestIdRef.current) {
          return;
        }
        const errName = err?.name || '';
        let mappedType: CameraErrorType = 'Unknown';
        let userMessage = err?.message || 'Failed to acquire camera feed.';

        if (errName === 'NotAllowedError' || errName === 'PermissionDeniedError') {
          mappedType = 'NotAllowedError';
          userMessage = 'Camera permission denied. Please enable camera access in browser settings.';
        } else if (errName === 'NotFoundError' || errName === 'DevicesNotFoundError') {
          mappedType = 'NotFoundError';
          userMessage = 'Camera disconnected. Please reconnect your video device.';
        } else if (errName === 'NotReadableError' || errName === 'TrackStartError') {
          mappedType = 'NotReadableError';
          userMessage = 'Camera is already in use by another application or process.';
        } else if (errName === 'OverconstrainedError') {
          mappedType = 'OverconstrainedError';
          userMessage = 'Camera does not satisfy the requested resolution or framerate constraints.';
        }

        setCameraStatus('error');
        setError(userMessage);
        setErrorType(mappedType);
        setStream(null);
      } finally {
        isSwitchingRef.current = false;
      }
    },
    [idealWidth, idealHeight, idealFrameRate, stopTracks, enumerateDevices]
  );

  // Stop camera feed
  const stopCamera = useCallback(() => {
    stopTracks();
    setStream(null);
    setCameraStatus('idle');
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, [stopTracks]);

  // Switch to another camera device
  const switchDevice = useCallback(
    async (deviceId: string) => {
      await startCamera(deviceId);
    },
    [startCamera]
  );

  // Initialize and handle device changes
  useEffect(() => {
    let mounted = true;
    isMountedRef.current = true;

    if (autoStart) {
      startCamera();
    } else {
      enumerateDevices();
    }

    const handleDeviceChange = () => {
      if (mounted) {
        enumerateDevices();
      }
    };

    if (typeof navigator !== 'undefined' && navigator.mediaDevices?.addEventListener) {
      navigator.mediaDevices.addEventListener('devicechange', handleDeviceChange);
    }

    return () => {
      mounted = false;
      isMountedRef.current = false;
      requestIdRef.current += 1;
      isSwitchingRef.current = false;
      if (typeof navigator !== 'undefined' && navigator.mediaDevices?.removeEventListener) {
        navigator.mediaDevices.removeEventListener('devicechange', handleDeviceChange);
      }
      stopTracks();
    };
  }, [autoStart, startCamera, enumerateDevices, stopTracks]);

  return {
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
    enumerateDevices,
  };
}
