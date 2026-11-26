import React, { useEffect } from 'react';

export interface CameraFeedProps {
  stream: MediaStream | null;
  videoRef: React.RefObject<HTMLVideoElement>;
  isMirrored?: boolean;
  onStartCamera?: () => void;
  className?: string;
  children?: React.ReactNode;
}

export const CameraFeed: React.FC<CameraFeedProps> = ({
  stream,
  videoRef,
  isMirrored = true,
  onStartCamera,
  className = '',
  children,
}) => {
  useEffect(() => {
    if (videoRef.current) {
      if (videoRef.current.srcObject !== stream) {
        videoRef.current.srcObject = stream;
      }
    }
  }, [stream, videoRef]);

  return (
    <div
      className={`camera-feed-container relative overflow-hidden rounded-xl bg-slate-900 shadow-2xl border border-slate-800 flex items-center justify-center ${className}`}
      data-testid="camera-feed-container"
    >
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        style={{
          position: 'absolute',
          top: 0,
          left: 0,
          width: '100%',
          height: '100%',
          objectFit: 'cover',
          transform: isMirrored ? 'scaleX(-1)' : 'none',
          WebkitTransform: isMirrored ? 'scaleX(-1)' : 'none',
        }}
        className="w-full h-full object-cover block mirror-video"
        data-testid="camera-video"
      />
      {stream === null && onStartCamera && (
        <div
          className="absolute inset-0 z-10 bg-slate-950/80 p-6 flex flex-col items-center justify-center text-center gap-4"
          data-testid="camera-standby-overlay"
        >
          <h3 className="text-xl font-semibold text-white">Camera Standby</h3>
          <p className="text-sm font-normal text-slate-300 max-w-sm">
            Start camera feed to resume live hand tracking and fingerspelling. Accumulated buffer text is preserved.
          </p>
          <button
            type="button"
            onClick={onStartCamera}
            className="bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold px-4 py-2 rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 transition cursor-pointer"
          >
            Start Camera Feed
          </button>
        </div>
      )}
      {children}
    </div>
  );
};
