import { forwardRef, memo, useCallback, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { Eye, Grid3x3, Info, Maximize2, Minimize2, PanelRight, RotateCcw } from 'lucide-react';
import type { Dancer3DApi as LegacyDancer3DApi } from '@/three/dancer3d';
import type {
  ActiveRigMode,
  Dancer3DApi as V2Dancer3DApi,
  QualityProfile,
  StageFraming,
  ValidationPoseSelection,
} from '@/three/dancer3dV2';
import { clearClipCache, type ClipBundle, type ExtraPosesBundle } from '@/three/clipLoader';
import { clearPeakCache } from '@/lib/audio';
import { usePrefersReducedMotion } from '@/hooks/useMediaQuery';
import {
  beatAt,
  beatPulseAt,
  findFrameAtTime,
  idleFrame,
  onsetPulseAt,
  talaPositionLabel,
} from '@/studio/job';
import type { AudioSyncMetrics } from '@/studio/useAudioPlayer';
import { formatTimecode, prettyAdavu } from '@/lib/format';
import type { ChoreographyJob, MotionFrame, PhraseSegment } from '@/lib/types';

export interface StudioStageHandle {
  renderAt: (time: number) => void;
  resetMotion: () => void;
  getCanvas: () => HTMLCanvasElement | null;
}

interface StudioStageProps {
  job: ChoreographyJob | null;
  view: '3d' | '2d';
  onViewChange: (view: '3d' | '2d') => void;
  framing: StageFraming;
  onFramingChange: (framing: StageFraming) => void;
  handDepthScale: number;
  activeSegment: PhraseSegment | null;
  onReplayPhrase?: () => void;
  clipBundle?: ClipBundle | null;
  extraPoses?: ExtraPosesBundle | null;
  validationPose?: ValidationPoseSelection | null;
  onSelectClipById?: (clipId: string) => Promise<void>;
  onSelectValidationPose?: (pose: ValidationPoseSelection | null) => void;
  getSyncMetrics?: () => AudioSyncMetrics;
  getPlaybackState?: () => string;
}

type AnyDancerApi = LegacyDancer3DApi | V2Dancer3DApi;

function isV2Api(api: AnyDancerApi): api is V2Dancer3DApi {
  return 'setActiveClip' in api;
}

const V2_CHARACTER_ENABLED = import.meta.env.VITE_NRITYA_CHARACTER_V2 === 'true';
const BHAIRAVI_PREVIEW_ENABLED = import.meta.env.VITE_NRITYA_BHAIRAVI_PREVIEW === 'true';
const LIVE_HUMAN_MODEL = BHAIRAVI_PREVIEW_ENABLED
  ? '/models/nritya-bhairavi-style-v05.glb'
  : import.meta.env.VITE_NRITYA_R08_PREVIEW === 'true'
    ? '/models/nritya-human-dancer-r08.glb'
    : undefined;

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

export const StudioStage = memo(forwardRef<StudioStageHandle, StudioStageProps>(function StudioStage(
  {
    job,
    view,
    onViewChange,
    framing,
    onFramingChange,
    handDepthScale,
    activeSegment,
    onReplayPhrase,
    clipBundle,
    extraPoses,
    validationPose,
    onSelectClipById,
    onSelectValidationPose,
    getSyncMetrics,
    getPlaybackState,
  },
  ref,
) {
  const stageRef = useRef<HTMLDivElement>(null);
  const viewportRef = useRef<HTMLDivElement>(null);
  const mountRef = useRef<HTMLDivElement>(null);
  const fallbackRef = useRef<HTMLCanvasElement>(null);
  const motionCheckCanvasRef = useRef<HTMLCanvasElement>(null);
  const checkDrawingRef = useRef(false);
  const needsPoseSnapRef = useRef(true);
  const apiRef = useRef<AnyDancerApi | null>(null);
  const mountedRef = useRef(true);
  const lastFrameRef = useRef<MotionFrame | null>(null);
  const lastTimeRef = useRef(0);
  const jobRef = useRef<ChoreographyJob | null>(job);
  const viewRef = useRef(view);
  const handScaleRef = useRef(handDepthScale);
  const framingRef = useRef<StageFraming>(framing);
  const clipBundleRef = useRef(clipBundle);
  const extraPosesRef = useRef(extraPoses);
  const validationPoseRef = useRef(validationPose);
  const timeLabelRef = useRef<HTMLSpanElement>(null);
  const beatLabelRef = useRef<HTMLSpanElement>(null);
  const hudLabelRef = useRef<HTMLSpanElement>(null);
  const lastLabelRef = useRef(0);
  const lastHudLabelRef = useRef(0);
  const lastBeatLabelRef = useRef('');
  const lastClipIdRef = useRef<string | null>(null);
  const lastValidationKeyRef = useRef<string | null>(null);
  const loadSeqRef = useRef(0);
  const activeEngineDisposeRef = useRef<(() => void) | null>(null);

  const onFramingChangeRef = useRef(onFramingChange);
  const onSelectClipByIdRef = useRef(onSelectClipById);
  const onSelectValidationPoseRef = useRef(onSelectValidationPose);
  const getSyncMetricsRef = useRef(getSyncMetrics);
  const getPlaybackStateRef = useRef(getPlaybackState);

  const [status, setStatus] = useState<'loading' | 'ready' | 'fallback'>('loading');
  const [rigMode, setRigMode] = useState<ActiveRigMode | 'legacy-67'>(
    V2_CHARACTER_ENABLED ? 'phase3c2-75' : 'legacy-67',
  );
  const [fallbackReason, setFallbackReason] = useState<string | null>(null);
  const [fullscreen, setFullscreen] = useState(false);
  const [motionCheck, setMotionCheck] = useState(false);
  const [fullscreenError, setFullscreenError] = useState<string | null>(null);
  const [skeletonVisible, setSkeletonVisible] = useState(false);
  const [wireframe, setWireframe] = useState(false);
  const [qualityProfile, setQualityProfile] = useState<QualityProfile>('high');
  const qualityProfileRef = useRef(qualityProfile);
  const fallbackReasonRef = useRef(fallbackReason);
  fallbackReasonRef.current = fallbackReason;

  const reduceMotion = usePrefersReducedMotion();
  const reduceMotionRef = useRef(reduceMotion);

  jobRef.current = job;
  viewRef.current = view;
  handScaleRef.current = handDepthScale;
  framingRef.current = framing;
  clipBundleRef.current = clipBundle;
  extraPosesRef.current = extraPoses;
  validationPoseRef.current = validationPose;
  qualityProfileRef.current = qualityProfile;
  reduceMotionRef.current = reduceMotion;
  onFramingChangeRef.current = onFramingChange;
  onSelectClipByIdRef.current = onSelectClipById;
  onSelectValidationPoseRef.current = onSelectValidationPose;
  getSyncMetricsRef.current = getSyncMetrics;
  getPlaybackStateRef.current = getPlaybackState;

  // The redesigned rig is a local optional asset. A fresh clone uses
  // the bundled landmark renderer; prepared clips have a separate opt-in.
  const hasLiveUpload = Boolean(job && !clipBundle && !validationPose);
  const liveUploadEnabled = hasLiveUpload && Boolean(LIVE_HUMAN_MODEL);
  const desiredEngine: 'legacy67' | 'v2-75' =
    liveUploadEnabled || (V2_CHARACTER_ENABLED && !hasLiveUpload) ? 'v2-75' : 'legacy67';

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

  const drawMotionCheck = useCallback((frame: MotionFrame) => {
    const canvas = motionCheckCanvasRef.current;
    if (!canvas) return;
    const { width, height } = canvas.getBoundingClientRect();
    if (width < 2 || height < 2) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    drawPose(ctx, frame, width, height);
    canvas.dataset.frameTime = frame.t.toFixed(3);
  }, []);

  const flushHud = useCallback((time: number, force = false) => {
    const activeJob = jobRef.current;
    const beat = activeJob ? beatAt(activeJob.audio_analysis.beats, time) : null;
    const now = performance.now();
    if (force || now - lastLabelRef.current > 90) {
      lastLabelRef.current = now;
      if (timeLabelRef.current) {
        timeLabelRef.current.textContent = activeJob ? formatTimecode(time) : '0:00.00';
      }
      if (beatLabelRef.current && activeJob) {
        const label = `Tala ${talaPositionLabel(beat, activeJob.audio_analysis.tala_beats)}`;
        if (label !== lastBeatLabelRef.current) {
          lastBeatLabelRef.current = label;
          beatLabelRef.current.textContent = label;
        }
      }
    }
    if (hudLabelRef.current && apiRef.current && isV2Api(apiRef.current) && (force || now - lastHudLabelRef.current > 240)) {
      lastHudLabelRef.current = now;
      const perf = apiRef.current.getPerfSnapshot();
      const morphs = apiRef.current.getMorphInfluences();
      const abd = Math.max(morphs.PSD_Axilla_Abduct_L ?? 0, morphs.PSD_Axilla_Abduct_R ?? 0);
      const add = Math.max(morphs.PSD_Axilla_Adduct_L ?? 0, morphs.PSD_Axilla_Adduct_R ?? 0);
      const rigTag =
        apiRef.current.getActiveRigMode() === 'production-fallback-67'
          ? 'Fallback67'
          : `PSD ${abd.toFixed(2)}/${add.toFixed(2)}`;
      hudLabelRef.current.textContent = `${perf.fpsEstimate.toFixed(0)} FPS · ${perf.drawCalls} DC · ${rigTag}`;
    }
  }, []);

  const renderAt = useCallback(
    (time: number, forceHud = false) => {
      lastTimeRef.current = time;
      const activeJob = jobRef.current;
      const frame = activeJob
        ? findFrameAtTime(activeJob.frames, time) ?? { ...idleFrame(), t: time }
        : { ...idleFrame(), t: time };
      lastFrameRef.current = frame;

      const beat = activeJob ? beatAt(activeJob.audio_analysis.beats, time) : null;
      const options = {
        beatPulse: activeJob ? beatPulseAt(activeJob.audio_analysis.beats, time) : 0,
        onsetPulse: activeJob ? onsetPulseAt(activeJob.audio_analysis.perc_onsets_s, time) : 0,
        isSam: Boolean(beat?.is_sam),
        beatEnergy: beat?.energy ?? 0.35,
        affectLabel: activeJob?.affect?.label ?? 'flowing',
        handDepthScale: handScaleRef.current,
        clockS: time,
        idlePhase: reduceMotionRef.current ? 0 : time,
        snap: needsPoseSnapRef.current,
      };

      const activeApi = apiRef.current;
      if (viewRef.current === '3d' && activeApi) {
        needsPoseSnapRef.current = false;
        if (isV2Api(activeApi)) {
          const fallback67 = activeApi.getActiveRigMode() === 'production-fallback-67';
          const activePose = validationPoseRef.current;
          const activeClip = clipBundleRef.current;
          const clipId = activeClip?.clip_id ?? null;
          if (activePose && !fallback67) {
            const validationKey = `${activePose.source}:${activePose.frame}`;
            if (lastValidationKeyRef.current !== validationKey) {
              activeApi.clearValidationPose();
              activeApi.setValidationPose(activePose.source, activePose.frame, extraPosesRef.current ?? null);
              lastClipIdRef.current = null;
              lastValidationKeyRef.current = validationKey;
            }
          } else if (activeClip && !fallback67) {
            if (lastClipIdRef.current !== clipId || lastValidationKeyRef.current !== null) {
              activeApi.clearValidationPose();
              activeApi.setActiveClip(activeClip);
              lastClipIdRef.current = clipId;
              lastValidationKeyRef.current = null;
            }
            activeApi.setClipTime(time);
          } else {
            if (lastClipIdRef.current !== null || lastValidationKeyRef.current !== null) {
              activeApi.clearValidationPose();
              activeApi.setActiveClip(null);
              lastClipIdRef.current = null;
              lastValidationKeyRef.current = null;
            }
            activeApi.update(frame, options);
          }
        } else {
          activeApi.update(frame, options);
        }
      } else {
        drawFallback(frame);
      }

      if (checkDrawingRef.current) drawMotionCheck(frame);
      flushHud(time, forceHud);
    },
    [drawFallback, drawMotionCheck, flushHud],
  );

  const renderAtRef = useRef(renderAt);
  renderAtRef.current = renderAt;

  const initStageRig = useCallback(
    async (opts?: { modelUrl?: string; disableFallback?: boolean; engineOverride?: 'legacy67' | 'v2-75' }): Promise<boolean> => {
      const mount = mountRef.current;
      if (!mount) return false;
      const loadSeq = ++loadSeqRef.current;
      const isSuperseded = () => !mountedRef.current || loadSeqRef.current !== loadSeq;
      const targetEngine = opts?.engineOverride ?? desiredEngine;

      activeEngineDisposeRef.current?.();
      activeEngineDisposeRef.current = null;
      apiRef.current = null;

      setStatus('loading');
      try {
        const useLiveHuman = liveUploadEnabled && !opts?.engineOverride;
        const useV2 = useLiveHuman || (V2_CHARACTER_ENABLED && targetEngine === 'v2-75');

        if (!useV2) {
          const legacyMod = await import('@/three/dancer3d');
          if (isSuperseded()) return false;
          const legacyApi = legacyMod.default;
          activeEngineDisposeRef.current = () => legacyApi.dispose();
          await legacyApi.load({ mount });
          if (isSuperseded()) {
            legacyApi.dispose();
            return false;
          }
          if (!legacyApi.ready) {
            throw new Error('The 3D character did not finish loading.');
          }
          apiRef.current = legacyApi;
          setRigMode('legacy-67');
          setStatus('ready');
          setFallbackReason(null);
          const rect = viewportRef.current?.getBoundingClientRect();
          if (rect) legacyApi.resize(rect.width, rect.height);
          const legacyFraming =
            framingRef.current === 'upper' || framingRef.current === 'wide' ? framingRef.current : 'full';
          legacyApi.setFraming(legacyFraming);
          renderAtRef.current(lastTimeRef.current, true);
          return true;
        }

        const v2Mod = await import('@/three/dancer3dV2');
        if (isSuperseded()) return false;
        const v2Api = v2Mod.default;
        activeEngineDisposeRef.current = () => v2Api.dispose();
        const result = await v2Api.load({
          mount,
          modelUrl: useLiveHuman ? LIVE_HUMAN_MODEL : opts?.modelUrl,
          liveUploadModel: useLiveHuman,
          // A clean checkout has this existing bundled asset, not the local fallback copy.
          fallbackModelUrl: useLiveHuman ? '/models/natya_dancer.glb' : undefined,
          disableFallback: opts?.disableFallback,
          qualityProfile: qualityProfileRef.current,
          onContextLost: () => {
            if (!mountedRef.current) return;
            setStatus('fallback');
            setFallbackReason('WebGL context lost — showing recorded 2D joints.');
            if (lastFrameRef.current) drawFallback(lastFrameRef.current);
          },
          onContextRestored: () => {
            if (!mountedRef.current) return;
            setStatus('ready');
            setFallbackReason(null);
            renderAtRef.current(lastTimeRef.current, true);
          },
        });
        if (isSuperseded()) {
          v2Api.dispose();
          return false;
        }
        if (!v2Api.ready) {
          throw new Error(result.fallbackReason ?? 'The 3D character did not finish loading.');
        }
        apiRef.current = v2Api;
        setRigMode(result.activeRigMode);
        setStatus('ready');
        setFallbackReason(result.fallbackReason);
        lastClipIdRef.current = null;
        lastValidationKeyRef.current = null;
        const rect = viewportRef.current?.getBoundingClientRect();
        if (rect) v2Api.resize(rect.width, rect.height);
        v2Api.setFraming(framingRef.current);
        renderAtRef.current(lastTimeRef.current, true);
        return true;
      } catch (error) {
        if (isSuperseded()) return false;
        apiRef.current?.dispose();
        apiRef.current = null;
        setStatus('fallback');
        setFallbackReason(error instanceof Error ? error.message : 'The 3D stage could not start.');
        if (lastFrameRef.current) drawFallback(lastFrameRef.current);
        return false;
      }
    },
    [desiredEngine, drawFallback, liveUploadEnabled],
  );

  const getCanvas = useCallback(() => {
    if (viewRef.current === '3d' && apiRef.current) {
      return apiRef.current.getCanvas();
    }
    return fallbackRef.current;
  }, []);

  const resetMotion = useCallback(() => {
    needsPoseSnapRef.current = true;
  }, []);

  useImperativeHandle(ref, () => ({ renderAt, resetMotion, getCanvas }), [getCanvas, renderAt, resetMotion]);

  useEffect(() => {
    renderAt(lastTimeRef.current, true);
  }, [clipBundle, extraPoses, validationPose, renderAt]);

  useEffect(() => {
    mountedRef.current = true;
    void initStageRig();

    if (import.meta.env.VITE_NRITYA_CHARACTER_V2 === 'true' && import.meta.env.VITE_PHASE3G_DIAGNOSTICS === 'true') {
      const win = window as Window & {
        __NATYA_PHASE3G_LAB__?: Record<string, unknown>;
      };
      win.__NATYA_PHASE3G_LAB__ = {
        get ready() {
          return apiRef.current?.ready ?? false;
        },
        getActiveRigMode: () =>
          apiRef.current && isV2Api(apiRef.current) ? apiRef.current.getActiveRigMode() : 'legacy-67',
        getFallbackReason: () =>
          apiRef.current && isV2Api(apiRef.current) ? apiRef.current.getFallbackReason() : fallbackReasonRef.current,
        isContextLost: () =>
          apiRef.current && isV2Api(apiRef.current) ? apiRef.current.isContextLost() : false,
        inspectStructure: () =>
          apiRef.current && isV2Api(apiRef.current) ? apiRef.current.inspectStructure() : null,
        getPerfSnapshot: () =>
          apiRef.current && isV2Api(apiRef.current) ? apiRef.current.getPerfSnapshot() : null,
        getMorphInfluences: () =>
          apiRef.current && isV2Api(apiRef.current) ? apiRef.current.getMorphInfluences() : {},
        getSyncMetrics: () => getSyncMetricsRef.current?.() ?? null,
        getPlaybackState: () => getPlaybackStateRef.current?.() ?? 'unknown',
        clearClipCache: () => clearClipCache(),
        clearPeakCache: () => clearPeakCache(),
        reloadModel: async (modelUrl?: string, opts?: { disableFallback?: boolean }) => {
          const ok = await initStageRig({ modelUrl, disableFallback: opts?.disableFallback });
          const cur = apiRef.current;
          return {
            ok,
            activeRigMode: cur && isV2Api(cur) ? cur.getActiveRigMode() : ok ? 'legacy-67' : '2d-canvas',
            fallbackReason: cur && isV2Api(cur) ? cur.getFallbackReason() : null,
          };
        },
        setClipTime: (timeS: number, snap = true) => {
          lastTimeRef.current = timeS;
          const cur = apiRef.current;
          if (!cur) return;
          if (isV2Api(cur) && cur.getActiveRigMode() !== 'production-fallback-67') {
            cur.setClipTime(timeS, { snap });
            flushHud(timeS, true);
          } else {
            renderAtRef.current(timeS, true);
          }
        },
        setFraming: (mode: StageFraming) => {
          onFramingChangeRef.current(mode);
          const cur = apiRef.current;
          if (!cur) return;
          if (isV2Api(cur)) cur.setFraming(mode);
          else cur.setFraming(mode === 'upper' || mode === 'wide' ? mode : 'full');
        },
        setQualityProfile: (profile: QualityProfile) => {
          setQualityProfile(profile);
          if (apiRef.current && isV2Api(apiRef.current)) apiRef.current.setQualityProfile(profile);
        },
        setSkeletonVisible: (visible: boolean) => {
          setSkeletonVisible(visible);
          if (apiRef.current && isV2Api(apiRef.current)) apiRef.current.setSkeletonVisible(visible);
        },
        setWireframe: (enabled: boolean) => {
          setWireframe(enabled);
          if (apiRef.current && isV2Api(apiRef.current)) apiRef.current.setWireframe(enabled);
        },
        selectClipById: async (clipId: string) => {
          if (onSelectClipByIdRef.current) await onSelectClipByIdRef.current(clipId);
        },
        selectValidationPose: (pose: ValidationPoseSelection | null) => {
          onSelectValidationPoseRef.current?.(pose);
        },
      };
    }

    return () => {
      mountedRef.current = false;
      loadSeqRef.current += 1;
      activeEngineDisposeRef.current?.();
      activeEngineDisposeRef.current = null;
      apiRef.current?.dispose();
      apiRef.current = null;
    };
  }, [desiredEngine, flushHud, initStageRig]);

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
    const cur = apiRef.current;
    if (!cur) return;
    if (isV2Api(cur)) cur.setFraming(framing);
    else cur.setFraming(framing === 'upper' || framing === 'wide' ? framing : 'full');
    if (viewRef.current === '2d' && lastFrameRef.current) {
      drawFallback(lastFrameRef.current);
    } else {
      renderAt(lastTimeRef.current);
    }
  }, [drawFallback, framing, renderAt]);

  useEffect(() => {
    const cur = apiRef.current;
    if (cur && isV2Api(cur)) cur.setSkeletonVisible(skeletonVisible);
  }, [skeletonVisible]);

  useEffect(() => {
    const cur = apiRef.current;
    if (cur && isV2Api(cur)) cur.setWireframe(wireframe);
  }, [wireframe]);

  useEffect(() => {
    const cur = apiRef.current;
    if (cur && isV2Api(cur)) cur.setQualityProfile(qualityProfile);
  }, [qualityProfile]);

  useEffect(() => {
    apiRef.current?.resetHandContinuity();
    resetMotion();
    renderAt(lastTimeRef.current);
  }, [job, renderAt, resetMotion]);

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
  const canCompareMotion = Boolean(job && !clipBundle && !validationPose && effectiveView === '3d');
  const showMotionCheck = canCompareMotion && motionCheck;
  checkDrawingRef.current = showMotionCheck;

  useEffect(() => {
    const canvas = motionCheckCanvasRef.current;
    if (!showMotionCheck || !canvas) return;
    const draw = () => {
      if (lastFrameRef.current) drawMotionCheck(lastFrameRef.current);
    };
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [drawMotionCheck, showMotionCheck]);

  const showFallbackNote = status === 'fallback';
  const showV2Tools = V2_CHARACTER_ENABLED && effectiveView === '3d' && rigMode !== 'legacy-67';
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
              {effectiveView === '2d'
                ? 'Landmark view'
                : rigMode === 'nritya-human-75'
                  ? 'Redesigned dancer'
                  : V2_CHARACTER_ENABLED
                    ? rigMode === 'phase3c2-75'
                    ? 'Phase 3C.2 · 75 DEF bones'
                    : rigMode === 'production-fallback-67'
                      ? 'Fallback 3D stage'
                      : 'Live song · 3D stage'
                  : '3D stage'}
            </span>
            {V2_CHARACTER_ENABLED && validationPose && rigMode === 'phase3c2-75' && (
              <span className="stage__chip stage__chip--accent">{validationPose.label}</span>
            )}
            {!job && !validationPose && (
              <span className="stage__chip stage__chip--quiet">Recorded resting pose</span>
            )}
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

            {canCompareMotion && (
              <button
                type="button"
                className="stage__motion-toggle"
                aria-pressed={showMotionCheck}
                onClick={() => setMotionCheck((current) => !current)}
              >
                <PanelRight size={14} aria-hidden="true" />
                Motion check
              </button>
            )}

            {effectiveView === '3d' && (
              <label className="stage__camera">
                <span className="visually-hidden">Camera framing</span>
                <select
                  value={framing}
                  onChange={(event) => onFramingChange(event.target.value as StageFraming)}
                >
                  <option value="full">Full body</option>
                  <option value="upper">Upper body</option>
                  <option value="wide">Wide stage</option>
                  {BHAIRAVI_PREVIEW_ENABLED && rigMode === 'nritya-human-75' && !showV2Tools && (
                    <option value="hands">Hands &amp; expression</option>
                  )}
                  {showV2Tools && (
                    <>
                      <option value="shoulder">Shoulder PSD</option>
                      <option value="hands">Hands &amp; mudras</option>
                      <option value="feet">Feet &amp; contact</option>
                    </>
                  )}
                </select>
              </label>
            )}

            {showV2Tools && (
              <>
                <button
                  type="button"
                  className={`stage__icon${skeletonVisible ? ' is-active' : ''}`}
                  aria-pressed={skeletonVisible}
                  aria-label="Toggle 75-bone skeleton helper"
                  title="Toggle 75-bone skeleton"
                  onClick={() => setSkeletonVisible((v) => !v)}
                >
                  <Eye size={15} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className={`stage__icon${wireframe ? ' is-active' : ''}`}
                  aria-pressed={wireframe}
                  aria-label="Toggle wireframe mesh"
                  title="Toggle wireframe"
                  onClick={() => setWireframe((v) => !v)}
                >
                  <Grid3x3 size={15} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className={`stage__icon stage__icon--text${qualityProfile === 'low' ? ' is-active' : ''}`}
                  aria-pressed={qualityProfile === 'low'}
                  title="Switch quality profile (High vs Low)"
                  onClick={() => setQualityProfile((p) => (p === 'high' ? 'low' : 'high'))}
                >
                  {qualityProfile === 'low' ? 'LOW' : 'HQ'}
                </button>
                <button
                  type="button"
                  className="stage__icon"
                  aria-label="Reset camera orbit"
                  title="Reset camera orbit"
                  onClick={() => {
                    if (apiRef.current && isV2Api(apiRef.current)) apiRef.current.resetOrbit();
                  }}
                >
                  <RotateCcw size={15} aria-hidden="true" />
                </button>
              </>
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
              {V2_CHARACTER_ENABLED && validationPose
                ? validationPose.label
                : !job
                  ? 'Resting pose'
                  : activeSegment
                    ? prettyAdavu(activeSegment.adavu)
                    : 'Between phrases'}
            </span>
            <span className="stage__beat" ref={beatLabelRef}>
              {V2_CHARACTER_ENABLED && validationPose
                ? 'Validation pose'
                : job
                  ? 'Tala —'
                  : 'Awaiting a recording'}
            </span>
          </div>
          {V2_CHARACTER_ENABLED ? (
            <div className="stage__telemetry">
              <span className="stage__hud" ref={hudLabelRef}>Ready</span>
              <span className="stage__time" ref={timeLabelRef}>0:00.00</span>
            </div>
          ) : (
            <span className="stage__time" ref={timeLabelRef}>0:00.00</span>
          )}
        </div>

        {rigMode === 'production-fallback-67' && effectiveView === '3d' && fallbackReason && (
          <p className="stage__notice" role="status">
            <Info size={14} aria-hidden="true" />
            <span>
              75-bone character unavailable: {fallbackReason}. Showing the fallback 3D rig.
            </span>
            <button
              type="button"
              className="stage__notice-btn"
              onClick={() => void initStageRig()}
            >
              Retry 3D model
            </button>
          </p>
        )}
        {showFallbackNote && (
          <p className="stage__notice" role="status" title={fallbackReason ?? undefined}>
            <Info size={14} aria-hidden="true" />
            <span>
              {fallbackReason
                ? `3D unavailable (${fallbackReason}). Showing the recorded joints in 2D.`
                : '3D unavailable in this browser. Showing the recorded joints in 2D.'}
            </span>
            <button
              type="button"
              className="stage__notice-btn"
              onClick={() => void initStageRig()}
            >
              Retry 3D
            </button>
          </p>
        )}
        {fullscreenError && (
          <p className="stage__notice stage__notice--error" role="alert">{fullscreenError}</p>
        )}
      </div>
      {showMotionCheck && (
        <section className="stage__motion-check" aria-label="Motion check · recorded landmarks">
          <header className="stage__motion-head">
            <strong>Recorded landmarks</strong>
            <span>Same playback time</span>
          </header>
          <canvas ref={motionCheckCanvasRef} className="stage__motion-canvas" aria-hidden="true" />
          <div className="stage__motion-note">
            <p>Compare the tracked pose with the 3D dancer. Untracked hands are not drawn here.</p>
            <button type="button" className="stage__motion-replay" disabled={!onReplayPhrase} onClick={onReplayPhrase}>
              Replay this phrase
            </button>
          </div>
        </section>
      )}
      <p className="visually-hidden" aria-live="polite">
        {activeSegment
          ? `Now showing ${prettyAdavu(activeSegment.adavu)}, recorded phrase ${activeSegment.index + 1}.`
          : job
            ? 'The stage is ready.'
            : 'No choreography has been generated yet.'}
      </p>
    </div>
  );
}));
