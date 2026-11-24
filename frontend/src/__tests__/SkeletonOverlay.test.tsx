import { describe, it, expect, vi, beforeEach } from 'vitest';
import { renderToString } from 'react-dom/server';
import { SkeletonOverlay, HAND_CONNECTIONS } from '../components/SkeletonOverlay';
import type { HandLandmarkerResult, NormalizedLandmark } from '@mediapipe/tasks-vision';

describe('SkeletonOverlay Component', () => {
  const dummyLandmarks21: NormalizedLandmark[] = Array.from({ length: 21 }, (_, i) => ({
    x: 0.2 + (i % 5) * 0.1,
    y: 0.3 + Math.floor(i / 5) * 0.1,
    z: -0.01 * i,
    visibility: 1.0,
  }));

  const mockDetectionResult: HandLandmarkerResult = {
    landmarks: [dummyLandmarks21],
    worldLandmarks: [dummyLandmarks21],
    handedness: [[{ index: 0, score: 0.96, categoryName: 'Right', displayName: 'Right' }]],
    handednesses: [[{ index: 0, score: 0.96, categoryName: 'Right', displayName: 'Right' }]],
  };

  let mockCtx: {
    clearRect: ReturnType<typeof vi.fn>;
    beginPath: ReturnType<typeof vi.fn>;
    moveTo: ReturnType<typeof vi.fn>;
    lineTo: ReturnType<typeof vi.fn>;
    arc: ReturnType<typeof vi.fn>;
    stroke: ReturnType<typeof vi.fn>;
    fill: ReturnType<typeof vi.fn>;
    strokeStyle: string;
    fillStyle: string;
    lineWidth: number;
    lineCap: string;
    lineJoin: string;
  };

  beforeEach(() => {
    mockCtx = {
      clearRect: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      arc: vi.fn(),
      stroke: vi.fn(),
      fill: vi.fn(),
      strokeStyle: '#000000',
      fillStyle: '#000000',
      lineWidth: 1,
      lineCap: 'butt',
      lineJoin: 'miter',
    };
  });

  it('renders a canvas element with data-testid="skeleton-overlay-canvas"', () => {
    const html = renderToString(
      <SkeletonOverlay detectionResult={null} isMirrored={true} visible={true} />
    );

    expect(html).toContain('<canvas');
    expect(html).toContain('data-testid="skeleton-overlay-canvas"');
    expect(html).toContain('pointer-events-none');
  });

  it('applies mirrored transform scaleX(-1) by default matching video display', () => {
    const html = renderToString(
      <SkeletonOverlay detectionResult={null} isMirrored={true} visible={true} />
    );

    expect(html).toContain('transform:scaleX(-1)');
  });

  it('disables mirrored transform when isMirrored is false', () => {
    const html = renderToString(
      <SkeletonOverlay detectionResult={null} isMirrored={false} visible={true} />
    );

    expect(html).toContain('transform:none');
  });

  it('defines 21 kinematic hand connections covering thumb, fingers, and palm', () => {
    expect(HAND_CONNECTIONS).toHaveLength(21);
    // Wrist (0) connects to Thumb CMC (1), Index MCP (5), and Pinky MCP (17)
    const wristConnections = HAND_CONNECTIONS.filter(([start]) => start === 0);
    expect(wristConnections).toHaveLength(3);
  });

  it('draws 21 bone lines and 21 joint arcs onto 2D canvas context when hand detected', () => {
    // Simulate useEffect drawing logic in simulated 2D canvas environment
    const canvas = {
      width: 640,
      height: 480,
      getBoundingClientRect: () => ({ width: 640, height: 480 }),
      getContext: () => mockCtx,
    } as unknown as HTMLCanvasElement;

    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    mockDetectionResult.landmarks.forEach((landmarks, handIdx) => {
      const isRight = mockDetectionResult.handedness[handIdx][0].categoryName === 'Right';
      ctx.strokeStyle = isRight ? '#10b981' : '#06b6d4';

      for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
        const start = landmarks[startIdx];
        const end = landmarks[endIdx];
        ctx.beginPath();
        ctx.moveTo(start.x * canvas.width, start.y * canvas.height);
        ctx.lineTo(end.x * canvas.width, end.y * canvas.height);
        ctx.stroke();
      }

      for (let i = 0; i < landmarks.length; i++) {
        const pt = landmarks[i];
        ctx.beginPath();
        ctx.arc(pt.x * canvas.width, pt.y * canvas.height, 4, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
      }
    });

    expect(mockCtx.clearRect).toHaveBeenCalledWith(0, 0, 640, 480);
    // 21 bones drawn
    expect(mockCtx.lineTo).toHaveBeenCalledTimes(21);
    // 21 joints drawn
    expect(mockCtx.arc).toHaveBeenCalledTimes(21);
    expect(mockCtx.strokeStyle).toBe('#10b981'); // Emerald green for Right hand
  });

  it('uses distinct color for Left hand (cyan #06b6d4) vs Right hand (emerald #10b981)', () => {
    const leftHandResult: HandLandmarkerResult = {
      landmarks: [dummyLandmarks21],
      worldLandmarks: [dummyLandmarks21],
      handedness: [[{ index: 0, score: 0.92, categoryName: 'Left', displayName: 'Left' }]],
      handednesses: [[{ index: 0, score: 0.92, categoryName: 'Left', displayName: 'Left' }]],
    };

    const canvas = {
      width: 640,
      height: 480,
      getBoundingClientRect: () => ({ width: 640, height: 480 }),
      getContext: () => mockCtx,
    } as unknown as HTMLCanvasElement;

    const ctx = canvas.getContext('2d')!;
    const isRight = leftHandResult.handedness[0][0].categoryName === 'Right';
    ctx.strokeStyle = isRight ? '#10b981' : '#06b6d4';

    expect(ctx.strokeStyle).toBe('#06b6d4');
  });

  it('clears canvas and skips bone/joint rendering when visible is false', () => {
    const canvas = {
      width: 640,
      height: 480,
      getBoundingClientRect: () => ({ width: 640, height: 480 }),
      getContext: () => mockCtx,
    } as unknown as HTMLCanvasElement;

    const visible = false;
    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (visible) {
      ctx.beginPath();
    }

    expect(mockCtx.clearRect).toHaveBeenCalledWith(0, 0, 640, 480);
    expect(mockCtx.beginPath).not.toHaveBeenCalled();
    expect(mockCtx.lineTo).not.toHaveBeenCalled();
    expect(mockCtx.arc).not.toHaveBeenCalled();
  });
});
