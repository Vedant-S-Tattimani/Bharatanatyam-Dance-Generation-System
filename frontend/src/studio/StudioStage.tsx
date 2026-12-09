import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { Info, Maximize2, Minimize2 } from 'lucide-react';
import type { Dancer3DApi } from '@/three/dancer3d';
import { usePrefersReducedMotion } from '@/hooks/useMediaQuery';
import {
  beatAt,
  beatPulseAt,
  findFrameAtTime,
  idleFrame,
  onsetPulseAt,
  talaPositionLabel,
} from '@/studio/job';
import { formatTimecode, prettyAdavu } from '@/lib/format';
import type { ChoreographyJob, MotionFrame, PhraseSegment } from '@/lib/types';

export interface StudioStageHandle {
  renderAt: (time: number) => void;
  getCanvas: () => HTMLCanvasElement | null;
}

interface StudioStageProps {
  job: ChoreographyJob | null;
  view: '3d' | '2d';
  onViewChange: (view: '3d' | '2d') => void;
  framing: 'full' | 'upper' | 'wide';
  onFramingChange: (framing: 'full' | 'upper' | 'wide') => void;
  handDepthScale: number;
  activeSegment: PhraseSegment | null;
}

const POSE_EDGES: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 7],
  [0, 4], [4, 5], [5, 6], [6, 8],
  [9, 10], [11, 12], [11, 13], [13, 15],
  [15, 17], [15, 19], [15, 21], [17, 19],
  [12, 14], [14, 16], [16, 18], [16, 20],
  [16, 22], [18, 20], [11, 23], [12, 24],
  [23, 24], [23, 25], [24, 26], [25, 27],
  [26, 28], [27, 29], [28, 30], [29, 31],
  [30, 32], [27, 31], [28, 32],
];

const HAND_EDGES: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

function drawHand(
  ctx: CanvasRenderingContext2D,
  wrist: number[] | undefined,
  landmarks: number[][] | null | undefined,
  scale: number,
  centerX: number,
  centerY: number,
): void {
  if (!wrist || !Array.isArray(landmarks) || landmarks.length < 21) return;
  const points = landmarks.map((landmark) => {
    const x = Number(wrist[0]) + (Number(landmark[0]) || 0);
    const y = Number(wrist[1]) + (Number(landmark[1]) || 0);
    return [centerX + x * scale, centerY + y * scale] as [number, number];
  });

  ctx.save();
  ctx.strokeStyle = 'rgba(214, 175, 126, 0.55)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (const [a, b] of HAND_EDGES) {
    const start = points[a];
    const end = points[b];
    if (!start || !end) continue;
    ctx.moveTo(start[0], start[1]);
    ctx.lineTo(end[0], end[1]);
  }
  ctx.stroke();
  ctx.fillStyle = 'rgba(232, 208, 174, 0.7)';
  for (const point of points) {
    ctx.beginPath();
    ctx.arc(point[0], point[1], 0.9, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawPose(ctx: CanvasRenderingContext2D, frame: MotionFrame, width: number, height: number): void {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (ctx.canvas.width !== Math.round(width * dpr) || ctx.canvas.height !== Math.round(height * dpr)) {
    ctx.canvas.width = Math.round(width * dpr);
    ctx.canvas.height = Math.round(height * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const backdrop = ctx.createLinearGradient(0, 0, 0, height);
  backdrop.addColorStop(0, '#1c1512');
  backdrop.addColorStop(1, '#120d0b');
  ctx.fillStyle = backdrop;
  ctx.fillRect(0, 0, width, height);

  const glow = ctx.createRadialGradient(width / 2, height * 0.42, 20, width / 2, height * 0.42, height * 0.72);
  glow.addColorStop(0, 'rgba(166, 110, 62, 0.17)');
  glow.addColorStop(1, 'rgba(166, 110, 62, 0)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, width, height);

  const scale = Math.min(width / 3.7, height / 4.15);
  const centerX = width / 2;
  const centerY = height * 0.47;

  const floorY = centerY + 1.73 * scale;
  ctx.strokeStyle = 'rgba(214, 175, 126, 0.18)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.ellipse(centerX, floorY, Math.min(width * 0.3, 2.1 * scale), Math.max(8, scale * 0.16), 0, 0, Math.PI * 2);
  ctx.stroke();

  const points = frame.pose_world.map((point) => {
    const x = Number(point?.[0]) || 0;
    const y = Number(point?.[1]) || 0;
    return [centerX + x * scale, centerY + y * scale] as [number, number];
  });

  const shoulderL = points[11];
  const shoulderR = points[12];
  const hipL = points[23];
  const hipR = points[24];
  if (shoulderL && shoulderR && hipL && hipR) {
    ctx.fillStyle = 'rgba(232, 208, 174, 0.055)';
    ctx.beginPath();
    ctx.moveTo(shoulderL[0], shoulderL[1]);
    ctx.lineTo(shoulderR[0], shoulderR[1]);
    ctx.lineTo(hipR[0], hipR[1]);
    ctx.lineTo(hipL[0], hipL[1]);
    ctx.closePath();
    ctx.fill();
  }

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = 'rgba(241, 232, 218, 0.78)';
  ctx.lineWidth = Math.max(1.4, scale * 0.036);
  ctx.beginPath();
  for (const [a, b] of POSE_EDGES) {
    const start = points[a];
    const end = points[b];
    if (!start || !end) continue;
    ctx.moveTo(start[0], start[1]);
    ctx.lineTo(end[0], end[1]);
  }
  ctx.stroke();

  ctx.fillStyle = 'rgba(205, 160, 105, 0.94)';
  points.forEach((point, index) => {
    if (index === 0) return;
    const radius = index === 11 || index === 12 || index === 23 || index === 24 ? 2.6 : 1.9;
    ctx.beginPath();
    ctx.arc(point[0], point[1], radius, 0, Math.PI * 2);
    ctx.fill();
  });

  const head = points[0];
  if (head) {
    ctx.beginPath();
    ctx.arc(head[0], head[1] - scale * 0.045, Math.max(5, scale * 0.095), 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(205, 160, 105, 0.92)';
    ctx.fill();
  }
  ctx.restore();

  drawHand(ctx, points[15], frame.left_hand_rel, scale, centerX, centerY);
  drawHand(ctx, points[16], frame.right_hand_rel, scale, centerX, centerY);
}

export const StudioStage = forwardRef<StudioStageHandle, StudioStageProps>(function StudioStage(
  { job, view, onViewChange, framing, onFramingChange, handDepthScale, activeSegment },
  ref,
) {
  const stageRef = useRef<HTMLDivElement>(null);
  const viewportRef = useRef<HTMLDivElement>(null);
  const mountRef = useRef<HTMLDivElement>(null);
  const fallbackRef = useRef<HTMLCanvasElement>(null);
  const apiRef = useRef<Dancer3DApi | null>(null);
  const lastFrameRef = useRef<MotionFrame | null>(null);
  const lastTimeRef = useRef(0);
  const jobRef = useRef<ChoreographyJob | null>(job);
  const viewRef = useRef(view);
  const handScaleRef = useRef(handDepthScale);
  const framingRef = useRef(framing);
  const timeLabelRef = useRef<HTMLSpanElement>(null);
  const beatLabelRef = useRef<HTMLSpanElement>(null);
  const lastLabelRef = useRef(0);
  const lastBeatLabelRef = useRef('');

  const [status, setStatus] = useState<'loading' | 'ready' | 'fallback'>('loading');
  const [fallbackReason, setFallbackReason] = useState<string | null>(null);
  const [fullscreen, setFullscreen] = useState(false);
  const [fullscreenError, setFullscreenError] = useState<string | null>(null);
  const reduceMotion = usePrefersReducedMotion();
  const reduceMotionRef = useRef(reduceMotion);

  jobRef.current = job;
  viewRef.current = view;
  handScaleRef.current = handDepthScale;
  framingRef.current = framing;
  reduceMotionRef.current = reduceMotion;

  const drawFallback = useCallback((frame: MotionFrame) => {
    const canvas = fallbackRef.current;
    const viewport = viewportRef.current;
    if (!canvas || !viewport) return;
    const rect = viewport.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    drawPose(ctx, frame, rect.width, rect.height);
  }, []);

  const renderAt = useCallback((time: number) => {
    lastTimeRef.current = time;
    const activeJob = jobRef.current;
    const frame = activeJob
      ? findFrameAtTime(activeJob.frames, time) ?? idleFrame()
      : idleFrame();
    lastFrameRef.current = frame;

    const beat = activeJob ? beatAt(activeJob.audio_analysis.beats, time) : null;
    const options = {
      beatPulse: activeJob ? beatPulseAt(activeJob.audio_analysis.beats, time) : 0,
      onsetPulse: activeJob ? onsetPulseAt(activeJob.audio_analysis.perc_onsets_s, time) : 0,
      isSam: Boolean(beat?.is_sam),
      beatEnergy: beat?.energy ?? 0.35,
      affectLabel: activeJob?.affect.label ?? 'flowing',
      handDepthScale: handScaleRef.current,
      clockS: time,
      idlePhase: reduceMotionRef.current ? 0 : time,
    };

    if (viewRef.current === '3d' && apiRef.current) {
      apiRef.current.update(frame, options);
    } else {
      drawFallback(frame);
    }

    if (performance.now() - lastLabelRef.current > 90) {
      lastLabelRef.current = performance.now();
      if (timeLabelRef.current) {
        timeLabelRef.current.textContent = activeJob || jobRef.current ? formatTimecode(time) : '0:00.00';
      }
      if (beatLabelRef.current && activeJob) {
        const label = `Tala ${talaPositionLabel(beat, activeJob.audio_analysis.tala_beats)}`;
        if (label !== lastBeatLabelRef.current) {
          lastBeatLabelRef.current = label;
          beatLabelRef.current.textContent = label;
        }
      }
    }
  }, [drawFallback]);

  const getCanvas = useCallback(() => {
    if (viewRef.current === '3d' && apiRef.current) {
      return apiRef.current.getCanvas();
    }
    return fallbackRef.current;
  }, []);

  useImperativeHandle(ref, () => ({ renderAt, getCanvas }), [getCanvas, renderAt]);

  // Load the bundled rig once. A failed WebGL/GLB load falls back to recorded 2D joints.
  useEffect(() => {
    let cancelled = false;
    const mount = mountRef.current;
    if (!mount) return;

    setStatus('loading');

    (async () => {
      try {
        const module = await import('@/three/dancer3d');
        if (cancelled) return;
        const api = module.default;
        await api.load({ mount });
        if (cancelled) {
          api.dispose();
          return;
        }
        apiRef.current = api;
        setStatus('ready');
        setFallbackReason(null);
        const rect = viewportRef.current?.getBoundingClientRect();
        if (rect) api.resize(rect.width, rect.height);
        api.setFraming(framingRef.current);
        renderAt(lastTimeRef.current);
      } catch (error) {
        if (cancelled) return;
        apiRef.current?.dispose();
        apiRef.current = null;
        setStatus('fallback');
        setFallbackReason(error instanceof Error ? error.message : 'The 3D stage could not start.');
        if (lastFrameRef.current) drawFallback(lastFrameRef.current);
      }
    })();

    return () => {
      cancelled = true;
      apiRef.current?.dispose();
      apiRef.current = null;
    };
  }, [drawFallback, renderAt]);

  // Keep renderer and fallback canvas in step with the panel.
  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport) return;
    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect) return;
      apiRef.current?.resize(rect.width, rect.height);
      if (lastFrameRef.current) drawFallback(lastFrameRef.current);
    });
    observer.observe(viewport);
    return () => observer.disconnect();
  }, [drawFallback]);

  useEffect(() => {
    apiRef.current?.setFraming(framing);
    renderAt(lastTimeRef.current);
  }, [framing, renderAt]);

  useEffect(() => {
    apiRef.current?.resetHandContinuity();
    renderAt(lastTimeRef.current);
  }, [job, renderAt]);

  useEffect(() => {
    if (view === '2d' || status === 'fallback') {
      if (lastFrameRef.current) drawFallback(lastFrameRef.current);
    } else {
      renderAt(lastTimeRef.current);
    }
  }, [view, status, drawFallback, renderAt]);

  useEffect(() => {
    const onChange = () => setFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', onChange);
    return () => document.removeEventListener('fullscreenchange', onChange);
  }, []);

  const toggleFullscreen = async () => {
    const element = stageRef.current;
    if (!element) return;
    setFullscreenError(null);
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await element.requestFullscreen();
    } catch {
      setFullscreenError('Full screen is not available in this browser.');
    }
  };

  const effectiveView = view === '3d' && status === 'ready' ? '3d' : '2d';
  const showFallbackNote = status === 'fallback';
  const canFullscreen = typeof document !== 'undefined' && Boolean(document.fullscreenEnabled);

  return (
    <div
      className={`stage${fullscreen ? ' is-fullscreen' : ''}`}
      ref={stageRef}
      data-view={effectiveView}
    >
      <div className="stage__viewport" ref={viewportRef}>
        <div
          className="stage__scene"
          ref={mountRef}
          aria-hidden="true"
          style={{ visibility: effectiveView === '3d' ? 'visible' : 'hidden' }}
        />
        <canvas
          ref={fallbackRef}
          className="stage__fallback"
          aria-hidden="true"
          style={{ visibility: effectiveView === '2d' ? 'visible' : 'hidden' }}
        />

        <div className="stage__top">
          <div className="stage__chips">
            <span className="stage__chip">
              {effectiveView === '3d' ? '3D stage' : 'Landmark view'}
            </span>
            {!job && <span className="stage__chip stage__chip--quiet">Recorded resting pose</span>}
          </div>
          <div className="stage__tools">
            <div className="stage-toggle" role="group" aria-label="Stage renderer">
              <button
                type="button"
                aria-pressed={effectiveView === '3d'}
                disabled={status !== 'ready'}
                onClick={() => onViewChange('3d')}
                title={status !== 'ready' ? fallbackReason ?? 'The 3D stage is still loading' : '3D stage'}
              >
                3D
              </button>
              <button
                type="button"
                aria-pressed={effectiveView === '2d'}
                onClick={() => onViewChange('2d')}
              >
                2D
              </button>
            </div>

            {effectiveView === '3d' && (
              <label className="stage__camera">
                <span className="visually-hidden">Camera framing</span>
                <select
                  value={framing}
                  onChange={(event) => onFramingChange(event.target.value as 'full' | 'upper' | 'wide')}
                >
                  <option value="full">Full body</option>
                  <option value="upper">Upper body</option>
                  <option value="wide">Wide stage</option>
                </select>
              </label>
            )}

            {canFullscreen && (
              <button
                type="button"
                className="stage__icon"
                aria-label={fullscreen ? 'Exit full screen' : 'Enter full screen'}
                title={fullscreen ? 'Exit full screen' : 'Full screen'}
                onClick={() => void toggleFullscreen()}
              >
                {fullscreen ? <Minimize2 size={17} aria-hidden="true" /> : <Maximize2 size={17} aria-hidden="true" />}
              </button>
            )}
          </div>
        </div>

        {status === 'loading' && (
          <div className="stage__loading" role="status">
            <span className="spinner spinner--dark" aria-hidden="true" />
            <p>Preparing the 3D stage</p>
            <p className="stage__loading-note">Loading the recorded dancer mesh once.</p>
          </div>
        )}

        <div className="stage__bottom">
          <div className="stage__now">
            <span className="stage__adavu">
              {!job
                ? 'Resting pose'
                : activeSegment
                  ? prettyAdavu(activeSegment.adavu)
                  : 'Between phrases'}
            </span>
            <span className="stage__beat" ref={beatLabelRef}>
              {job ? 'Tala —' : 'Awaiting a recording'}
            </span>
          </div>
          <span className="stage__time" ref={timeLabelRef}>0:00.00</span>
        </div>

        {showFallbackNote && (
          <p className="stage__notice" role="status">
            <Info size={14} aria-hidden="true" />
            3D unavailable in this browser. Showing the recorded joints in 2D.
          </p>
        )}
        {fullscreenError && (
          <p className="stage__notice stage__notice--error" role="alert">{fullscreenError}</p>
        )}
      </div>
      <p className="visually-hidden" aria-live="polite">
        {activeSegment
          ? `Now showing ${prettyAdavu(activeSegment.adavu)}, recorded phrase ${activeSegment.index + 1}.`
          : job
            ? 'The stage is ready.'
            : 'No choreography has been generated yet.'}
      </p>
    </div>
  );
});
