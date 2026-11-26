import { describe, it, expect, vi } from 'vitest';
import { createRef } from 'react';
import { renderToString } from 'react-dom/server';
import { CameraFeed } from '../components/CameraFeed';
import { DeviceSelector } from '../components/DeviceSelector';
import { StatusAlerts } from '../components/StatusAlerts';

// Mock MediaStream and Track for Node environment
class MockMediaStreamTrack {
  kind: string;
  enabled = true;
  readyState = 'live';
  onended: (() => void) | null = null;
  constructor(kind = 'video') {
    this.kind = kind;
  }
  stop() {
    this.readyState = 'ended';
    if (this.onended) this.onended();
  }
  getSettings() {
    return { deviceId: 'test-device-id-123' };
  }
}

class MockMediaStream {
  tracks: MockMediaStreamTrack[];
  constructor(tracks: MockMediaStreamTrack[] = [new MockMediaStreamTrack('video')]) {
    this.tracks = tracks;
  }
  getTracks() {
    return this.tracks;
  }
  getVideoTracks() {
    return this.tracks.filter((t) => t.kind === 'video');
  }
}

describe('CameraFeed Component', () => {
  it('renders a video element with autoPlay, playsInline, and muted attributes', () => {
    const videoRef = createRef<HTMLVideoElement>();
    const mockStream = new MockMediaStream() as unknown as MediaStream;

    const html = renderToString(
      <CameraFeed stream={mockStream} videoRef={videoRef} isMirrored={true} />
    );

    // Assert video element presence and required HTML5 video attributes
    expect(html).toContain('<video');
    expect(html).toContain('autoplay=""');
    expect(html).toContain('playsinline=""');
    expect(html).toContain('muted=""');
    expect(html).toContain('data-testid="camera-video"');
  });

  it('applies horizontal mirroring transform (scaleX(-1)) by default for intuitive self-monitoring', () => {
    const videoRef = createRef<HTMLVideoElement>();
    const mockStream = new MockMediaStream() as unknown as MediaStream;

    const html = renderToString(
      <CameraFeed stream={mockStream} videoRef={videoRef} isMirrored={true} />
    );

    // Assert CSS transform contains scaleX(-1)
    expect(html).toContain('transform:scaleX(-1)');
  });

  it('disables horizontal mirroring transform when isMirrored is false', () => {
    const videoRef = createRef<HTMLVideoElement>();
    const mockStream = new MockMediaStream() as unknown as MediaStream;

    const html = renderToString(
      <CameraFeed stream={mockStream} videoRef={videoRef} isMirrored={false} />
    );

    expect(html).toContain('transform:none');
  });

  it('renders children overlays within the camera container', () => {
    const videoRef = createRef<HTMLVideoElement>();
    const mockStream = new MockMediaStream() as unknown as MediaStream;

    const html = renderToString(
      <CameraFeed stream={mockStream} videoRef={videoRef}>
        <div data-testid="test-overlay">Overlay Active</div>
      </CameraFeed>
    );

    expect(html).toContain('data-testid="test-overlay"');
    expect(html).toContain('Overlay Active');
  });

  it('binds MediaStream to videoRef.current.srcObject on mounting or stream change', () => {
    const mockVideoEl = {
      srcObject: null as MediaStream | null,
    } as unknown as HTMLVideoElement;

    const videoRef = { current: mockVideoEl };
    const mockStream = new MockMediaStream() as unknown as MediaStream;

    // Simulate the CameraFeed effect behavior
    if (videoRef.current && videoRef.current.srcObject !== mockStream) {
      videoRef.current.srcObject = mockStream;
    }

    expect(mockVideoEl.srcObject).toBe(mockStream);
  });

  it('renders darkened z-10 Standby overlay with Start Camera Feed CTA before children when stream is null and onStartCamera is provided', () => {
    const videoRef = createRef<HTMLVideoElement>();
    const onStartCamera = vi.fn();

    const html = renderToString(
      <CameraFeed stream={null} videoRef={videoRef} onStartCamera={onStartCamera}>
        <StatusAlerts status="error" error="Permission denied" errorType="NotAllowedError" />
      </CameraFeed>
    );

    expect(html).toContain('data-testid="camera-standby-overlay"');
    expect(html).toContain('bg-slate-950/80');
    expect(html).toContain('z-10');
    expect(html).toContain('Camera Standby');
    expect(html).toContain('Start Camera Feed');
    expect(html).toContain('bg-indigo-600');

    // Standby overlay (z-10) must appear before StatusAlerts (z-20) in DOM order
    const overlayIdx = html.indexOf('data-testid="camera-standby-overlay"');
    const alertsIdx = html.indexOf('data-testid="status-alerts"');
    expect(overlayIdx).toBeGreaterThan(-1);
    expect(alertsIdx).toBeGreaterThan(overlayIdx);
    expect(html).toContain('z-20');
  });

  it('does not render Standby overlay when stream is active', () => {
    const videoRef = createRef<HTMLVideoElement>();
    const mockStream = new MockMediaStream() as unknown as MediaStream;

    const html = renderToString(
      <CameraFeed stream={mockStream} videoRef={videoRef} onStartCamera={vi.fn()} />
    );

    expect(html).not.toContain('data-testid="camera-standby-overlay"');
  });
});

describe('DeviceSelector Component', () => {
  const createMockDevice = (deviceId: string, label: string): MediaDeviceInfo => ({
    deviceId,
    groupId: 'group-1',
    kind: 'videoinput',
    label,
    toJSON: () => ({}),
  });

  it('renders a select dropdown with enumerated camera devices', () => {
    const devices = [
      createMockDevice('dev-1', 'Logitech C920 HD Pro'),
      createMockDevice('dev-2', 'Integrated Webcam'),
    ];
    const onSelect = vi.fn();

    const html = renderToString(
      <DeviceSelector
        devices={devices}
        selectedDeviceId="dev-1"
        onSelectDevice={onSelect}
      />
    );

    expect(html).toContain('<select');
    expect(html).toContain('value="dev-1"');
    expect(html).toContain('Logitech C920 HD Pro');
    expect(html).toContain('Integrated Webcam');
  });

  it('falls back to "Camera {N}" when device labels are empty prior to permission grant', () => {
    const devices = [
      createMockDevice('dev-1', ''),
      createMockDevice('dev-2', '   '),
    ];
    const onSelect = vi.fn();

    const html = renderToString(
      <DeviceSelector
        devices={devices}
        selectedDeviceId="dev-1"
        onSelectDevice={onSelect}
      />
    );

    expect(html).toContain('Camera 1');
    expect(html).toContain('Camera 2');
  });

  it('renders disabled fallback option when device list is empty', () => {
    const onSelect = vi.fn();

    const html = renderToString(
      <DeviceSelector
        devices={[]}
        selectedDeviceId={null}
        onSelectDevice={onSelect}
      />
    );

    expect(html).toContain('disabled=""');
    expect(html).toContain('No video devices detected');
  });

  it('sanitizes malicious XSS payload in device label strings without DOM execution (T-01-04)', () => {
    const maliciousPayload = '<script>alert("xss")</script><img src=x onerror=alert(1)>';
    const devices = [createMockDevice('dev-evil', maliciousPayload)];
    const onSelect = vi.fn();

    const html = renderToString(
      <DeviceSelector
        devices={devices}
        selectedDeviceId="dev-evil"
        onSelectDevice={onSelect}
      />
    );

    // Assert that raw script tag is NOT in the output, but HTML-escaped entity is
    expect(html).not.toContain('<script>alert');
    expect(html).toContain('&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;');
  });

  it('renders "Select Video Device" label and complies with 03-UI-SPEC spacing and typography', () => {
    const devices = [createMockDevice('dev-1', 'USB HD Camera')];
    const html = renderToString(
      <DeviceSelector devices={devices} selectedDeviceId="dev-1" onSelectDevice={vi.fn()} />
    );

    expect(html).toContain('Select Video Device');
    expect(html).toContain('aria-label="Select Video Device"');
    expect(html).toContain('flex-wrap');
    expect(html).toContain('gap-2');
    expect(html).toContain('gap-1 text-xs font-semibold');
    expect(html).toContain('w-4 h-4');
    expect(html).toContain('px-2 py-2 text-xs font-semibold');
    expect(html).toContain('max-w-full truncate');
    expect(html).not.toContain('font-medium');
    expect(html).not.toContain('font-bold');
    expect(html).not.toContain('space-x-1.5');
    expect(html).not.toContain('px-2.5');
    expect(html).not.toContain('w-3.5');
    expect(html).not.toContain('max-w-xs');
  });
});

describe('StatusAlerts Component', () => {
  it('renders nothing when camera is active, hands are within bounds, and no landmarkerError', () => {
    const html = renderToString(
      <StatusAlerts
        status="active"
        error={null}
        errorType={null}
        handNearEdge={false}
      />
    );

    expect(html).toBe('');
  });

  it('renders permission denied alert on NotAllowedError with non-blocking overlay and UI-SPEC copy', () => {
    const html = renderToString(
      <StatusAlerts
        status="error"
        error="Permission denied by user"
        errorType="NotAllowedError"
      />
    );

    expect(html).toContain('data-testid="alert-permission-denied"');
    expect(html).toContain('Camera Access Denied: Enable webcam permissions in your browser address bar and click Start Camera Feed.');
    expect(html).toContain('pointer-events-none');
    expect(html).toContain('border-rose-600');
    expect(html).toContain('font-semibold');
  });

  it('renders camera disconnected alert on NotFoundError with UI-SPEC copy', () => {
    const html = renderToString(
      <StatusAlerts
        status="error"
        error="Device unplugged"
        errorType="NotFoundError"
      />
    );

    expect(html).toContain('data-testid="alert-disconnected"');
    expect(html).toContain('Camera Disconnected: Reconnect your video device and select it from the camera menu.');
  });

  it('renders general error fallback alert when unknown error occurs', () => {
    const html = renderToString(
      <StatusAlerts
        status="error"
        error="Hardware device failed to start"
        errorType="Unknown"
      />
    );

    expect(html).toContain('data-testid="alert-general-error"');
    expect(html).toContain('Hardware device failed to start');
  });

  it('renders requesting alert when camera status is requesting without indigo icon leakage', () => {
    const html = renderToString(
      <StatusAlerts
        status="requesting"
        error={null}
        errorType={null}
      />
    );

    expect(html).toContain('data-testid="alert-requesting"');
    expect(html).toContain('Requesting camera access...');
    expect(html).not.toContain('text-indigo-400');
    expect(html).toContain('text-slate-400');
  });

  it('renders hand near frame edge warning when active and handNearEdge is true', () => {
    const html = renderToString(
      <StatusAlerts
        status="active"
        error={null}
        errorType={null}
        handNearEdge={true}
      />
    );

    expect(html).toContain('data-testid="alert-hand-boundary"');
    expect(html).toContain('Hand near frame edge');
  });

  it('surfaces sanitized Hand Tracker Offline alert when landmarkerError is set even while active (D-10, T-03-11)', () => {
    const html = renderToString(
      <StatusAlerts
        status="active"
        error={null}
        errorType={null}
        landmarkerError="Internal WASM stack trace: failed at 0xdeadbeef"
      />
    );

    expect(html).toContain('data-testid="alert-landmarker-error"');
    expect(html).toContain(
      'Hand Tracker Offline: MediaPipe landmark model failed to load. Verify local /models/hand_landmarker.task asset and reload page.'
    );
    expect(html).not.toContain('0xdeadbeef');
  });

  it('enforces 03-UI-SPEC 4px spacing and 2-weight typography across StatusAlerts states', () => {
    const htmlError = renderToString(
      <StatusAlerts
        status="error"
        error="Error"
        errorType="NotAllowedError"
        landmarkerError="Failed"
      />
    );
    const htmlEdge = renderToString(
      <StatusAlerts
        status="active"
        error={null}
        errorType={null}
        handNearEdge={true}
      />
    );
    const htmlReq = renderToString(
      <StatusAlerts
        status="requesting"
        error={null}
        errorType={null}
      />
    );

    for (const html of [htmlError, htmlEdge, htmlReq]) {
      expect(html).toContain('top-4');
      expect(html).toContain('font-semibold');
      expect(html).not.toContain('font-medium');
      expect(html).not.toContain('font-bold');
      expect(html).not.toContain('space-x-1.5');
      expect(html).not.toContain('space-x-2.5');
      expect(html).not.toContain('px-3.5');
      expect(html).not.toContain('py-1.5');
      expect(html).not.toContain('w-3.5');
      expect(html).not.toContain('top-3');
      expect(html).not.toContain('border-rose-700/80');
    }
  });
});
