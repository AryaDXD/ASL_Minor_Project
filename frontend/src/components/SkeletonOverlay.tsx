import React, { useEffect, useRef } from 'react';
import type { HandLandmarkerResult, NormalizedLandmark } from '@mediapipe/tasks-vision';

/**
 * Standard 21-joint kinematic hand connections.
 * 4 bones per finger (MCP -> PIP -> DIP -> Tip), thumb CMC, and transverse palm knuckle arch.
 */
export const HAND_CONNECTIONS: [number, number][] = [
  // Thumb (4 connections)
  [0, 1], [1, 2], [2, 3], [3, 4],
  // Index finger (4 connections)
  [0, 5], [5, 6], [6, 7], [7, 8],
  // Middle finger (3 connections + palm connection from wrist to MCP)
  [9, 10], [10, 11], [11, 12],
  // Ring finger (3 connections)
  [13, 14], [14, 15], [15, 16],
  // Pinky finger (4 connections)
  [0, 17], [17, 18], [18, 19], [19, 20],
  // Knuckle transverse arch / palm base (3 connections)
  [5, 9], [9, 13], [13, 17],
];

export interface SkeletonOverlayProps {
  detectionResult: HandLandmarkerResult | null;
  videoRef?: React.RefObject<HTMLVideoElement> | null;
  isMirrored?: boolean;
  visible?: boolean;
  className?: string;
}

/**
 * HTML5 Canvas overlay rendering 21 3D joint landmarks and interconnecting bone lines
 * directly on top of the live video preview per LND-02.
 * Mitigates T-01-08 by keeping canvas local-only without pixel export.
 */
export const SkeletonOverlay: React.FC<SkeletonOverlayProps> = ({
  detectionResult,
  videoRef,
  isMirrored = true,
  visible = true,
  className = '',
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Sync canvas pixel buffer dimensions with its rendered layout dimensions
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const syncDimensions = () => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const targetWidth = Math.floor(rect.width);
        const targetHeight = Math.floor(rect.height);
        if (canvas.width !== targetWidth || canvas.height !== targetHeight) {
          canvas.width = targetWidth;
          canvas.height = targetHeight;
        }
      }
    };

    syncDimensions();
    window.addEventListener('resize', syncDimensions);
    return () => window.removeEventListener('resize', syncDimensions);
  }, []);

  // Draw skeleton bones and joints on detection updates
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Ensure dimensions match container rect before drawing
    const rect = canvas.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      const targetWidth = Math.floor(rect.width);
      const targetHeight = Math.floor(rect.height);
      if (canvas.width !== targetWidth || canvas.height !== targetHeight) {
        canvas.width = targetWidth;
        canvas.height = targetHeight;
      }
    }

    // Always clear canvas before redrawing
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // If disabled or no hands detected, keep canvas clear
    if (!visible || !detectionResult || !detectionResult.landmarks || detectionResult.landmarks.length === 0) {
      return;
    }

    const width = canvas.width;
    const height = canvas.height;

    // Calculate aspect-ratio scaling for object-cover alignment if video feed is available
    const video = videoRef?.current;
    let scaleX = width;
    let scaleY = height;
    let offsetX = 0;
    let offsetY = 0;

    if (video && video.videoWidth > 0 && video.videoHeight > 0) {
      const vWidth = video.videoWidth;
      const vHeight = video.videoHeight;
      const s = Math.max(width / vWidth, height / vHeight);
      scaleX = vWidth * s;
      scaleY = vHeight * s;
      offsetX = (width - scaleX) / 2;
      offsetY = (height - scaleY) / 2;
    }

    // Render each detected hand (up to 2 hands)
    detectionResult.landmarks.forEach((landmarks: NormalizedLandmark[], handIdx: number) => {
      if (!landmarks || landmarks.length !== 21) return;

      const handednessCategory = detectionResult.handedness?.[handIdx]?.[0];
      const isRight = handednessCategory?.categoryName === 'Right';

      // Accessible high-contrast colors: Emerald for Right hand, Cyan for Left hand
      const boneColor = isRight ? '#10b981' : '#06b6d4';
      const jointColor = isRight ? '#34d399' : '#22d3ee';
      const jointBorder = '#ffffff';

      // 1. Draw 21 interconnecting bone lines
      ctx.strokeStyle = boneColor;
      ctx.lineWidth = 3;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';

      for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
        const start = landmarks[startIdx];
        const end = landmarks[endIdx];
        if (!start || !end) continue;

        ctx.beginPath();
        ctx.moveTo(offsetX + start.x * scaleX, offsetY + start.y * scaleY);
        ctx.lineTo(offsetX + end.x * scaleX, offsetY + end.y * scaleY);
        ctx.stroke();
      }

      // 2. Draw 21 circular joint dots
      for (let i = 0; i < landmarks.length; i++) {
        const pt = landmarks[i];
        const px = offsetX + pt.x * scaleX;
        const py = offsetY + pt.y * scaleY;
        const radius = i === 0 ? 5 : i % 4 === 0 ? 4.5 : 3.5;

        ctx.beginPath();
        ctx.arc(px, py, radius, 0, 2 * Math.PI);
        ctx.fillStyle = jointColor;
        ctx.fill();
        ctx.strokeStyle = jointBorder;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    });
  }, [detectionResult, visible, videoRef]);

  return (
    <canvas
      ref={canvasRef}
      data-testid="skeleton-overlay-canvas"
      aria-label="3D hand landmark skeleton overlay"
      className={`skeleton-overlay absolute inset-0 w-full h-full pointer-events-none z-10 ${className}`}
      style={{
        position: 'absolute',
        top: 0,
        left: 0,
        width: '100%',
        height: '100%',
        pointerEvents: 'none',
        zIndex: 10,
        transform: isMirrored ? 'scaleX(-1)' : 'none',
        WebkitTransform: isMirrored ? 'scaleX(-1)' : 'none',
      }}
    />
  );
};
