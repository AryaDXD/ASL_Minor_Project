import { useCallback, useEffect, useRef, useState } from 'react';
import type { SpeechRate } from '../types/interpret';

export function isSpeechSynthesisSupported(): boolean {
  return (
    typeof window !== 'undefined' &&
    'speechSynthesis' in window &&
    Boolean(window.speechSynthesis) &&
    typeof SpeechSynthesisUtterance !== 'undefined'
  );
}

export function cancelSpeech(): void {
  if (
    typeof window !== 'undefined' &&
    'speechSynthesis' in window &&
    window.speechSynthesis
  ) {
    window.speechSynthesis.cancel();
  }
}

export function speakText(
  text: string,
  rate: SpeechRate,
  onEnd?: () => void
): boolean {
  if (!isSpeechSynthesisSupported()) {
    return false;
  }
  const trimmed = text.trim();
  if (trimmed.length === 0) {
    return false;
  }

  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(trimmed);
  utterance.rate = rate;

  if (onEnd) {
    utterance.onend = () => onEnd();
    utterance.onerror = () => onEnd();
  }

  window.speechSynthesis.speak(utterance);
  return true;
}

export interface UseSpeechSynthesisReturn {
  isSupported: boolean;
  isSpeaking: boolean;
  rate: SpeechRate;
  setRate: (rate: SpeechRate) => void;
  speak: (text: string) => void;
  stop: () => void;
  toggle: (text: string) => void;
}

export function useSpeechSynthesis(): UseSpeechSynthesisReturn {
  const [isSpeaking, setIsSpeaking] = useState<boolean>(false);
  const [rate, setRate] = useState<SpeechRate>(1.0);
  const activePlaybackIdRef = useRef<number>(0);
  const isSupported = isSpeechSynthesisSupported();

  useEffect(() => {
    return () => {
      activePlaybackIdRef.current += 1;
      cancelSpeech();
    };
  }, []);

  const stop = useCallback(() => {
    activePlaybackIdRef.current += 1;
    cancelSpeech();
    setIsSpeaking(false);
  }, []);

  const speak = useCallback(
    (text: string) => {
      const playbackId = ++activePlaybackIdRef.current;
      const started = speakText(text, rate, () => {
        if (activePlaybackIdRef.current === playbackId) {
          setIsSpeaking(false);
        }
      });
      setIsSpeaking(started);
    },
    [rate]
  );

  const toggle = useCallback(
    (text: string) => {
      if (isSpeaking) {
        stop();
      } else {
        speak(text);
      }
    },
    [isSpeaking, speak, stop]
  );

  return {
    isSupported,
    isSpeaking,
    rate,
    setRate,
    speak,
    stop,
    toggle,
  };
}
