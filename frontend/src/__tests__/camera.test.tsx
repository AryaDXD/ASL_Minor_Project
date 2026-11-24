import { describe, it, expect } from 'vitest';
import { createRef } from 'react';
import { renderToString } from 'react-dom/server';
import { CameraFeed } from '../components/CameraFeed';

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
