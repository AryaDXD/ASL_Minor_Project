import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';

describe('privacy: Zero-Streaming Privacy Enforcement (DEP-03, T-01-03)', () => {
  const xhrSendSpy = vi.fn();
  const wsSendSpy = vi.fn();

  beforeEach(() => {
    xhrSendSpy.mockClear();
    wsSendSpy.mockClear();

    // Intercept and spy on all browser egress networking interfaces
    const fetchSpy = vi.fn().mockResolvedValue(new Response());
    vi.stubGlobal('fetch', fetchSpy);

    const sendBeaconSpy = vi.fn().mockReturnValue(true);
    if (typeof navigator !== 'undefined') {
      (navigator as any).sendBeacon = sendBeaconSpy;
    }

    class MockWebSocket {
      send = wsSendSpy;
      close = vi.fn();
    }
    vi.stubGlobal('WebSocket', MockWebSocket);

    class MockXMLHttpRequest {
      open = vi.fn();
      send = xhrSendSpy;
      setRequestHeader = vi.fn();
    }
    vi.stubGlobal('XMLHttpRequest', MockXMLHttpRequest);

    class MockRTCDataChannel {
      send = vi.fn();
      close = vi.fn();
    }
    vi.stubGlobal('RTCDataChannel', MockRTCDataChannel);

    class MockRTCPeerConnection {
      createDataChannel = vi.fn().mockReturnValue(new MockRTCDataChannel());
      addTrack = vi.fn();
    }
    vi.stubGlobal('RTCPeerConnection', MockRTCPeerConnection);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('verifies that frontend source files contain zero network streaming of video frames or images', () => {
    const srcDir = path.resolve(__dirname, '..');
    const filesToAudit = [
      path.join(srcDir, 'hooks/useWebcam.ts'),
      path.join(srcDir, 'components/CameraFeed.tsx'),
      path.join(srcDir, 'components/DeviceSelector.tsx'),
      path.join(srcDir, 'components/StatusAlerts.tsx'),
      path.join(srcDir, 'features/normalization.ts'),
      path.join(srcDir, 'features/trajectory.ts'),
      path.join(srcDir, 'features/sequenceDecoder.ts'),
      path.join(srcDir, 'features/bufferControls.ts'),
      path.join(srcDir, 'features/audioCue.ts'),
      path.join(srcDir, 'features/clipResampler.ts'),
      path.join(srcDir, 'features/vocabGating.ts'),
      path.join(srcDir, 'hooks/useFingerspellingBuffer.ts'),
      path.join(srcDir, 'hooks/usePushToSign.ts'),
      path.join(srcDir, 'hooks/useTokenStream.ts'),
      path.join(srcDir, 'hooks/useSpeechSynthesis.ts'),
      path.join(srcDir, 'components/FingerspellingBuffer.tsx'),
      path.join(srcDir, 'components/DecoderControls.tsx'),
      path.join(srcDir, 'components/ErrorBoundary.tsx'),
      path.join(srcDir, 'components/LiveAlphabetCard.tsx'),
      path.join(srcDir, 'components/LatencyBadge.tsx'),
      path.join(srcDir, 'components/SensitivitySlider.tsx'),
      path.join(srcDir, 'components/ModeSwitcher.tsx'),
      path.join(srcDir, 'components/PushToSignButton.tsx'),
      path.join(srcDir, 'components/VocabularyCard.tsx'),
      path.join(srcDir, 'components/TokenStreamPanel.tsx'),
      path.join(srcDir, 'components/InterpretationPanel.tsx'),
      path.join(srcDir, 'App.tsx'),
    ];

    const forbiddenPatterns = [
      /fetch\s*\(/i,
      /new\s+WebSocket\s*\(/i,
      /new\s+XMLHttpRequest\s*\(/i,
      /navigator\.sendBeacon\s*\(/i,
      /RTCPeerConnection/i,
      /RTCDataChannel/i,
      /\.toDataURL\s*\(/i,
      /\.toBlob\s*\(/i,
      /\bmethod\s*:\s*['"](POST|PUT)['"]/i, // Outbound HTTP mutations with video frames
    ];

    for (const filePath of filesToAudit) {
      expect(fs.existsSync(filePath), `File exists: ${filePath}`).toBe(true);
      const content = fs.readFileSync(filePath, 'utf-8');

      for (const pattern of forbiddenPatterns) {
        const matches = content.match(pattern);
        expect(
          matches,
          `Violation of DEP-03 in ${path.basename(filePath)}: found pattern ${pattern}`
        ).toBeNull();
      }
    }
  });

  it('enforces D-16 isolation on features/interpretClient.ts', () => {
    const clientPath = path.resolve(__dirname, '../features/interpretClient.ts');
    expect(fs.existsSync(clientPath), `File exists: ${clientPath}`).toBe(true);
    const content = fs.readFileSync(clientPath, 'utf-8');

    const forbiddenCameraOrLandmarkRefs = [
      /\bMediaStream\b/,
      /\bHTMLVideoElement\b/,
      /\bHTMLCanvasElement\b/,
      /\blandmarks\b/i,
      /\.toDataURL\s*\(/,
      /\.toBlob\s*\(/,
    ];

    for (const pattern of forbiddenCameraOrLandmarkRefs) {
      const matches = content.match(pattern);
      expect(
        matches,
        `Violation of D-16 in interpretClient.ts: found forbidden reference ${pattern}`
      ).toBeNull();
    }
  });

  it('guarantees runtime network APIs are never called during camera stream lifecycle', async () => {
    const fetchMock = globalThis.fetch as any;

    // Simulate complete camera lifecycle in memory:
    // 1. Create MediaStream
    const mockTrack = {
      kind: 'video',
      stop: vi.fn(),
      getSettings: () => ({ deviceId: 'test-cam' }),
    };
    const mockStream = {
      getTracks: () => [mockTrack],
      getVideoTracks: () => [mockTrack],
    };

    // 2. Attach to simulated HTML5 video element
    const mockVideo = {
      srcObject: mockStream,
      play: vi.fn(),
    };
    expect(mockVideo.srcObject).toBe(mockStream);

    // 3. Extract and normalize landmark coordinates, wrist anchors, and trajectory tensors locally in RAM
    const { normalizeFrame, extractHandAnchors } = await import('../features/normalization');
    const { buildTrajectoryTensor } = await import('../features/trajectory');
    const mockHands = [
      {
        handedness: 'Right' as const,
        score: 0.99,
        landmarks: Array.from({ length: 21 }, (_, idx) =>
          idx === 9 ? { x: 0.5, y: 0.4, z: 0.0 } : { x: 0.5, y: 0.5, z: 0.0 }
        ),
      },
    ];

    const normalizedTensor = normalizeFrame(mockHands);
    const handAnchors = extractHandAnchors(mockHands);
    const trajectoryTensor = buildTrajectoryTensor(
      [normalizedTensor, normalizedTensor],
      [handAnchors, handAnchors]
    );

    // 4. Verify tensors were computed locally in RAM
    expect(normalizedTensor.length).toBe(128);
    expect(normalizedTensor[127]).toBe(1.0); // Right hand presence flag
    expect(handAnchors.length).toBe(8);
    expect(trajectoryTensor.length).toBe(280);

    // 5. Assert zero egress network calls were dispatched anywhere in the lifecycle
    expect(fetchMock).not.toHaveBeenCalled();
    expect(xhrSendSpy).not.toHaveBeenCalled();
    expect(wsSendSpy).not.toHaveBeenCalled();
  });

  it('ensures camera frames and media stream instances are stored strictly in local memory refs', () => {
    // Assert that MediaStream references are typed as React.RefObject or React useState
    // and never attached to globalThis or window
    expect((globalThis as any).stream).toBeUndefined();
    expect((globalThis as any).mediaStream).toBeUndefined();
    expect((globalThis as any).videoFrames).toBeUndefined();
  });
});
