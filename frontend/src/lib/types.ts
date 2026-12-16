export type Point3 = [number, number, number];

export interface HealthCatalogue {
  loaded: boolean;
  total_units: number;
  adavu_categories: string[];
}

export interface HealthResponse {
  status: string;
  cuda_available?: boolean;
  gpu_name?: string | null;
  catalogue?: HealthCatalogue;
  frontend_available?: boolean;
  demo_audio_available?: boolean;
  mudra_model?: {
    available: boolean;
    version: string | null;
    annotations?: {
      path: string;
      available: boolean;
      unit_count: number;
      label_count: number;
    };
  };
  transition_prior?: {
    available: boolean;
    version: string | null;
    summaries_available: boolean;
  };
  reference_model?: {
    available: boolean;
    atlas_url?: string;
    basis?: string;
    rigged?: boolean;
  };
  [key: string]: unknown;
}

export interface AdavuSummary {
  confirmed: boolean;
  clips_evaluated: number;
  clips_included: number;
  clean_segments: number;
  phrase_units: number;
  clean_dur_s: number;
}

export interface CatalogueSummary {
  version: string;
  quality_rules_status: string;
  quality_rules: {
    min_segment_s: number;
    min_hand_ratio: number;
    max_scale_cv: number;
    target_phrase_beats: number;
  };
  unconfirmed_categories_note: Record<string, string>;
  adavu_categories: string[];
  confirmed_adavu_categories: string[];
  total_units: number;
  confirmed_units: number;
  unconfirmed_units: number;
  per_adavu_summary: Record<string, AdavuSummary>;
  excluded_unconfirmed_aliases: string[];
  excluded_clips: Array<{ stem: string; adavu: string; reason: string }>;
}

export interface CatalogueUnit {
  unit_id: string;
  adavu: string;
  confirmed: boolean;
  source_stem: string;
  motion_path: string;
  fps: number;
  bpm: number;
  tala_beats: number;
  beat_source: string;
  beat_count: number;
  beat_times_s: number[];
  start_frame: number;
  end_frame: number;
  duration_s: number;
  left_hand_ratio: number;
  right_hand_ratio: number;
  start_pose: number[][];
  end_pose: number[][];
  start_left_hand: number[][] | null;
  start_right_hand: number[][] | null;
  end_left_hand: number[][] | null;
  end_right_hand: number[][] | null;
  start_travel_x: number;
  end_travel_x: number;
  foot_strikes: number[];
}

export interface CatalogueWithUnits extends CatalogueSummary {
  units: CatalogueUnit[];
}

export interface DemoInfo {
  available: boolean;
  filename: string | null;
  stem: string | null;
  description: string;
}

export interface MudraMetadata {
  model_id: string;
  created_at: string;
  task: string;
  license: string;
  class_names: string[];
  feature_description?: string;
  selection?: {
    selected_images?: number;
    max_per_class?: number;
    min_support?: number;
    [key: string]: unknown;
  };
  metrics?: {
    accuracy?: number;
    balanced_accuracy?: number;
    macro_f1?: number;
    weighted_f1?: number;
    train_samples?: number;
    test_samples?: number;
    train_images?: number;
    test_images?: number;
    grouped_by_image?: boolean;
    [key: string]: unknown;
  };
  dataset?: {
    repo_id?: string;
    revision?: string;
    license?: string;
    purpose?: string;
    [key: string]: unknown;
  };
  [key: string]: unknown;
}

export interface ModelInfo {
  available: boolean;
  version: string | null;
  load_error: string | null;
  metadata: MudraMetadata | null;
  annotations: {
    path: string;
    available: boolean;
    unit_count: number;
    label_count: number;
  };
  transition_prior: {
    available: boolean;
    version: string | null;
    load_error?: string | null;
    model_available: boolean;
    summaries_available: boolean;
    summary_unit_count?: number;
    metadata?: {
      task?: string;
      scope?: string;
      metrics?: {
        accuracy?: number;
        balanced_accuracy?: number;
        roc_auc?: number;
        average_precision?: number;
        chance_rate?: number;
        endpoint_distance_baseline_roc_auc?: number;
        [key: string]: unknown;
      };
      dataset?: Record<string, unknown>;
      [key: string]: unknown;
    } | null;
  };
  motion_refiner: {
    available: boolean;
    version: string | null;
    metrics?: {
      val_masked_mpjpe_torso?: number;
      corrupted_baseline_mpjpe_torso?: number;
      relative_error_reduction_pct?: number;
      val_hand_mae_torso?: number;
      val_arkit_mae?: number;
      [key: string]: unknown;
    } | null;
  };
}

export interface JobSummary {
  job_id: string;
  source_file: string;
  song_bpm: number;
  tala: string;
  duration_s: number;
  phrase_count: number;
  adavus_used: string[];
  source_available: boolean;
}

export interface Beat {
  index: number;
  time_s: number;
  tala_pos: number;
  is_sam: boolean;
  is_cadence_end?: boolean;
  local_bpm: number;
  energy: number;
}

export interface Affect {
  label: string;
  rasa_hint: string | null;
  intensity_score: number;
  energy_mean: number;
  energy_peak: number;
  dynamic_range: number;
  brightness_mean: number;
  onset_density_per_10s: number;
  basis: string;
}

export interface AudioAnalysis {
  source_file: string;
  duration_s: number;
  sample_rate: number;
  tala: string;
  tala_beats: number;
  separation_backend: string;
  separation_detail: string;
  tempo_octave_check: string;
  tempo_scale: number;
  offset_ms: number;
  bpm_median: number;
  first_sam_index: number | null;
  sam_source: string;
  beat_count: number;
  onset_count: number;
  perc_onsets_s: number[];
  strong_onsets_s?: number[];
  energy_curve: number[];
  brightness_curve: number[];
  musical_patterns: {
    tempo_stability: number;
    brightness_mean: number;
    dynamic_range: number;
    rhythmic_density_per_10s: number;
    tala_cycles_estimated: number;
    nadai?: {
      gati: string;
      subdivision: number;
      confidence: number;
    };
    cadence_count?: number;
    section_changes?: Array<{ beat_index: number; time_s: number; energy_delta: number; onsets_per_beat_delta: number }>;
  };
  nadai?: {
    gati: string;
    subdivision: number;
    confidence: number;
  };
  affect: Affect;
  beats: Beat[];
}

export interface TimelineEvent {
  time_s: number;
  unit_id: string;
  adavu: string;
  confirmed: boolean;
  source_stem: string;
  is_phrase_start: boolean;
  song_beat_index: number;
  mudra_labels: string[];
  mudra_confidence: number;
  transition_score: number | null;
}

export interface MotionFrame {
  t: number;
  pose_world: number[][];
  travel_x: number;
  jump_y: number;
  foot_l_y: number;
  foot_r_y: number;
  left_hand_rel?: number[][] | null;
  right_hand_rel?: number[][] | null;
  face_expr?: number[] | null;
  face_arkit?: number[] | null;
  adavu: string;
  source_stem: string;
  confirmed: boolean;
  f: number;
}

/** Options accepted by the bundled Three.js rig (frontend/src/three/dancer3d.js). */
export interface DancerUpdateOptions {
  beatPulse?: number;
  onsetPulse?: number;
  isSam?: boolean;
  beatEnergy?: number;
  affectLabel?: string;
  handDepthScale?: number;
  clockS?: number;
  idlePhase?: number;
  snap?: boolean;
}

export interface PlannedFootStrikes {
  strike_count: number;
  beat_count: number;
  median_ms: number;
  mean_ms: number;
  max_ms: number;
  median_frames: number;
  max_frames: number;
  beat_source: string;
  beat_period_ms: number;
  err_frac_of_period: number;
  same_tempo_random_baseline_ms: number;
}

export interface TransitionMetrics {
  transition_count: number;
  body: { count: number; median_torso: number; max_torso: number };
  hands: { count: number; median_torso: number; max_torso: number };
  foot_sliding: { count: number; median_torso: number; max_torso: number };
}

export interface MudraPlanning {
  enabled: boolean;
  weight: number;
  annotated_units: number;
  selected_labels: string[];
  basis: string;
}

export interface TransitionPlanning {
  enabled: boolean;
  weight: number;
  model: string;
  scored_joins: number;
  mean_score: number;
  basis: string;
  scope: string;
}

export interface FrameQuantizationCheck {
  count: number;
  median_ms: number;
  mean_ms: number;
  p95_ms: number;
  max_ms: number;
}

export interface PlannedPhrase {
  unit_id: string;
  adavu: string;
  source_stem: string;
  target_beats_s: number[];
  src_beats_s: number[];
  section_start: boolean;
  is_sam_start: boolean;
  cropped: boolean;
  window_bpm: number;
  target_energy: number | null;
  audio_rhythm?: {
    texture: 'sparse' | 'steady' | 'busy';
    onsets_per_beat: number;
    accented_beats: number;
    target_strikes_per_beat: number;
    source_strikes_per_beat: number | null;
    matched_accents: number | null;
  } | null;
  cost_terms: Record<string, number>;
  total_cost: number;
}

export interface ChoreographyJob {
  sequence_search?: { method: string; cost: number; full_units: number };
  phrase_plan?: PlannedPhrase[];
  job_id: string;
  audio_analysis: AudioAnalysis;
  song_bpm: number;
  tala: string;
  separation_backend: string;
  beat_source: string;
  affect: Affect;
  affect_timeline: Array<{ time_s: number; target_energy: number; adavu: string }>;
  include_unconfirmed: boolean;
  excluded_stems: string[];
  fps: number;
  duration_s: number;
  n_frames: number;
  phrase_count: number;
  adavus_used: string[];
  source_stems_used: string[];
  frame_quantization_check_ms: FrameQuantizationCheck;
  planned_foot_strikes_vs_beats: PlannedFootStrikes;
  transition_metrics: TransitionMetrics;
  mudra_planning: MudraPlanning;
  transition_planning: TransitionPlanning;
  motion_refinement?: Record<string, unknown> | null;
  timeline_events: TimelineEvent[];
  frames: MotionFrame[];
  source_available?: boolean;
  generation_recipe?: Record<string, unknown>;
  grid_realignment?: { parent_job_id: string; delta_ms: number };
}

/** The synchronous POST response omits audio_analysis; the client fetches the full job afterwards. */
export interface GenerationResponse {
  sequence_search?: ChoreographyJob['sequence_search'];
  phrase_plan?: PlannedPhrase[];
  job_id: string;
  song_bpm: number;
  tala: string;
  separation_backend: string;
  beat_source: string;
  affect: Affect | null;
  affect_timeline: Array<{ time_s: number; target_energy: number; adavu: string }> | null;
  musical_patterns: AudioAnalysis['musical_patterns'] | null;
  include_unconfirmed: boolean;
  excluded_stems: string[];
  fps: number;
  duration_s: number;
  n_frames: number;
  phrase_count: number;
  adavus_used: string[];
  source_stems_used: string[];
  frame_quantization_check_ms: FrameQuantizationCheck;
  planned_foot_strikes_vs_beats: PlannedFootStrikes;
  transition_metrics: TransitionMetrics;
  mudra_planning: MudraPlanning;
  transition_planning: TransitionPlanning;
  motion_refinement?: Record<string, unknown> | null;
  timeline_events: TimelineEvent[];
  frames: MotionFrame[];
}

export interface PhraseSegment {
  index: number;
  unitId: string;
  adavu: string;
  sourceStem: string;
  start: number;
  end: number;
  confirmed: boolean;
  mudraLabels: string[];
  mudraConfidence: number;
  transitionScore: number | null;
  event: TimelineEvent;
}

export type DurationMode = 'full' | '15' | '30' | '60';

export type TalaValue = 'adi' | 'rupaka' | 'misra_chapu' | 'khanda_chapu' | 'ata';

export interface TalaOption {
  value: TalaValue;
  label: string;
  beats: number;
  angams: string;
  description: string;
}

export const TALAS: TalaOption[] = [
  { value: 'adi', label: 'Adi', beats: 8, angams: '4 + 2 + 2', description: 'Laghu (4) + Drutam (2) + Drutam (2)' },
  { value: 'rupaka', label: 'Rupaka', beats: 6, angams: '2 + 4', description: 'Drutam (2) + Laghu (4)' },
  { value: 'misra_chapu', label: 'Misra Chapu', beats: 7, angams: '3 + 2 + 2', description: 'Three angams of 3 + 2 + 2' },
  { value: 'khanda_chapu', label: 'Khanda Chapu', beats: 5, angams: '2 + 3', description: 'Two angams of 2 + 3' },
  { value: 'ata', label: 'Ata', beats: 14, angams: '5 + 5 + 2 + 2', description: 'Two laghus and two drutams' },
];

export interface StudioSettings {
  tala: TalaValue;
  tempoScale: number;
  offsetMs: number;
  fps: 24 | 30 | 60;
  seed: number;
  useDemucs: boolean;
  includeUnconfirmed: boolean;
  allowedAdavus: string[];
  durationMode: DurationMode;
}

export const DEFAULT_SETTINGS: StudioSettings = {
  tala: 'adi',
  tempoScale: 1,
  offsetMs: 0,
  fps: 30,
  seed: 42,
  useDemucs: true,
  includeUnconfirmed: false,
  allowedAdavus: [],
  durationMode: 'full',
};

export interface PhotoCredit {
  file: string;
  title: string;
  alt: string;
  caption: string;
  artist: string;
  license: string;
  licenseUrl: string;
  source: string;
  width: number;
  height: number;
}

export interface EngineData {
  health: HealthResponse | null;
  catalogue: CatalogueSummary | null;
  model: ModelInfo | null;
  errors: string[];
}
