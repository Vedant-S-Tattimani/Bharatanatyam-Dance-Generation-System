import { memo, forwardRef, useEffect, useImperativeHandle, useRef } from 'react';
import { clamp, formatTime } from '@/lib/format';
import type { Beat, PhraseSegment } from '@/lib/types';

export interface WaveformHandle {
  setTime: (time: number) => void;
}

interface WaveformProps {
  peaks: Float32Array | null;
  duration: number;
  beats: Beat[];
  segments: PhraseSegment[];
  status: 'idle' | 'loading' | 'ready' | 'error';
  onSeek: (time: number) => void;
}

function drawWaveform(
  canvas: HTMLCanvasElement,
  peaks: Float32Array | null,
  beats: Beat[],
  segments: PhraseSegment[],
  duration: number,
): void {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(1, rect.width);
  const height = Math.max(1, rect.height);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const center = height * 0.56;
  ctx.strokeStyle = 'rgba(232, 217, 194, 0.12)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, center);
  ctx.lineTo(width, center);
  ctx.stroke();

  if (duration > 0 && segments.length > 0) {
    ctx.strokeStyle = 'rgba(232, 217, 194, 0.10)';
    ctx.setLineDash([3, 4]);
    for (const segment of segments.slice(1)) {
      const x = (segment.start / duration) * width;
      ctx.beginPath();
      ctx.moveTo(x, 4);
      ctx.lineTo(x, height - 4);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  if (peaks && peaks.length > 0) {
    const barWidth = Math.max(1, width / peaks.length - 0.7);
    const maxHeight = height * 0.7;
    for (let index = 0; index < peaks.length; index += 1) {
      const value = clamp(peaks[index] ?? 0, 0, 1);
      const barHeight = Math.max(1.5, value * maxHeight);
      const x = (index / peaks.length) * width;
      ctx.fillStyle = value > 0.72 ? 'rgba(214, 174, 124, 0.72)' : 'rgba(232, 217, 194, 0.33)';
      ctx.fillRect(x, center - barHeight / 2, barWidth, barHeight);
    }
  } else {
    ctx.strokeStyle = 'rgba(232, 217, 194, 0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = 0; x < width; x += 6) {
      const wobble = Math.sin(x * 0.09) * 2 + Math.sin(x * 0.023) * 3;
      ctx.moveTo(x, center - Math.abs(wobble));
      ctx.lineTo(x, center + Math.abs(wobble));
    }
    ctx.stroke();
  }

  if (duration > 0 && beats.length > 0) {
    for (const beat of beats) {
      const x = (beat.time_s / duration) * width;
      if (x < 0 || x > width) continue;
      ctx.strokeStyle = beat.is_sam ? 'rgba(214, 174, 124, 0.7)' : 'rgba(232, 217, 194, 0.2)';
      ctx.lineWidth = beat.is_sam ? 1.4 : 1;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, beat.is_sam ? 7 : 4);
      ctx.stroke();
    }
  }
}

export const Waveform = memo(
  forwardRef<WaveformHandle, WaveformProps>(function Waveform(
  { peaks, duration, beats, segments, status, onSeek },
  ref,
) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const playheadRef = useRef<HTMLDivElement>(null);
  const progressRef = useRef<HTMLDivElement>(null);
  const currentRef = useRef(0);
  const durationRef = useRef(duration);
  const draggingRef = useRef(false);
  const onSeekRef = useRef(onSeek);
  const sliderRef = useRef<HTMLDivElement>(null);
  durationRef.current = duration;
  onSeekRef.current = onSeek;

  const draw = () => {
    if (!canvasRef.current) return;
    drawWaveform(canvasRef.current, peaks, beats, segments, duration);
  };

  useEffect(() => {
    draw();
    const canvas = canvasRef.current;
    if (!canvas) return;
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [peaks, beats, segments, duration]);

  useImperativeHandle(ref, () => ({
    setTime(time: number) {
      currentRef.current = time;
      const total = durationRef.current;
      const fraction = total > 0 ? clamp(time / total, 0, 1) : 0;
      if (playheadRef.current) playheadRef.current.style.left = `${fraction * 100}%`;
      if (progressRef.current) progressRef.current.style.transform = `scaleX(${fraction})`;
      const slider = sliderRef.current;
      if (slider) {
        slider.setAttribute('aria-valuenow', time.toFixed(2));
        slider.setAttribute('aria-valuetext', `${formatTime(time)} of ${formatTime(total)}`);
      }
    },
  }), []);

  const seekFromEvent = (clientX: number) => {
    const canvas = canvasRef.current;
    if (!canvas || durationRef.current <= 0) return;
    const rect = canvas.getBoundingClientRect();
    const fraction = clamp((clientX - rect.left) / Math.max(1, rect.width), 0, 1);
    onSeekRef.current(fraction * durationRef.current);
  };

  const onPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (durationRef.current <= 0) return;
    draggingRef.current = true;
    event.currentTarget.setPointerCapture(event.pointerId);
    seekFromEvent(event.clientX);
  };

  const onPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    seekFromEvent(event.clientX);
  };

  const endDrag = (event: React.PointerEvent<HTMLDivElement>) => {
    draggingRef.current = false;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  const onKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (durationRef.current <= 0) return;
    let next: number | null = null;
    if (event.key === 'ArrowRight') next = currentRef.current + 1;
    else if (event.key === 'ArrowLeft') next = currentRef.current - 1;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = durationRef.current;
    if (next === null) return;
    event.preventDefault();
    onSeekRef.current(clamp(next, 0, durationRef.current));
  };

  const disabled = duration <= 0;

  return (
    <div className="waveform">
      <div
        className={`waveform__surface${disabled ? ' is-disabled' : ''}`}
        ref={sliderRef}
        role="slider"
        tabIndex={disabled ? -1 : 0}
        aria-label="Audio waveform and playhead"
        aria-valuemin={0}
        aria-valuemax={Math.max(0, Math.round(duration))}
        aria-valuenow={0}
        aria-valuetext={`0:00 of ${formatTime(duration)}`}
        aria-disabled={disabled}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onKeyDown={onKeyDown}
      >
        <canvas ref={canvasRef} className="waveform__canvas" aria-hidden="true" />
        <div className="waveform__progress" ref={progressRef} aria-hidden="true" />
        <div className="waveform__playhead" ref={playheadRef} aria-hidden="true">
          <span />
        </div>
        {status === 'loading' && <span className="waveform__badge">Reading waveform…</span>}
        {status === 'error' && <span className="waveform__badge">Waveform unavailable · seeking still works</span>}
      </div>
    </div>
  );
}));
