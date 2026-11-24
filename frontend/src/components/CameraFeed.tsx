import React, { useEffect } from 'react';

export interface CameraFeedProps {
  stream: MediaStream | null;
  videoRef: React.RefObject<HTMLVideoElement>;
  isMirrored?: boolean;
  className?: string;
  children?: React.ReactNode;
}

export const CameraFeed: React.FC<CameraFeedProps> = ({
  stream,
  videoRef,
  isMirrored = true,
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
      {children}
    </div>
  );
};
