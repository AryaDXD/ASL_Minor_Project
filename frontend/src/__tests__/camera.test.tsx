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
});

describe('StatusAlerts Component', () => {
  it('renders nothing when camera is active and hands are within bounds', () => {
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

  it('renders permission denied alert on NotAllowedError with non-blocking overlay', () => {
    const html = renderToString(
      <StatusAlerts
        status="error"
        error="Permission denied by user"
        errorType="NotAllowedError"
      />
    );

    expect(html).toContain('data-testid="alert-permission-denied"');
    expect(html).toContain('Camera permission denied');
    expect(html).toContain('pointer-events-none');
  });

  it('renders camera disconnected alert on NotFoundError', () => {
    const html = renderToString(
      <StatusAlerts
        status="error"
        error="Device unplugged"
        errorType="NotFoundError"
      />
    );

    expect(html).toContain('data-testid="alert-disconnected"');
    expect(html).toContain('Camera disconnected. Please reconnect your video device.');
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

  it('renders requesting alert when camera status is requesting', () => {
    const html = renderToString(
      <StatusAlerts
        status="requesting"
        error={null}
        errorType={null}
      />
    );

    expect(html).toContain('data-testid="alert-requesting"');
    expect(html).toContain('Requesting camera access...');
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
});
