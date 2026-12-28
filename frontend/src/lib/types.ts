export interface AudioTrack {
  audio_index: number
  stream_index?: number
  codec?: string
  lang_code?: string
  language?: string
  title?: string
  channels?: number
  channels_desc?: string
  channel_layout?: string
  is_default?: boolean
  display?: string
}

export interface SubtitleStream {
  index: number
  codec_name?: string
  lang_code?: string
  language?: string
  title?: string
  is_text?: boolean
}

export interface MediaProbe {
  path: string
  filename: string
  clean_title: string
  movie_id: string
  video_res: string
  video_codec: string
  duration_sec: number
  duration_str: string
  size_mb: number
  audio_tracks: AudioTrack[]
  recommended_track: number
  subtitle_streams: SubtitleStream[]
  has_cached_transcript: boolean
  cached_word_counts: Record<string, number>
  express_eligible?: boolean
  express_sub_source?: string
  express_sub_label?: string
  transcript_is_express?: boolean
  transcript_is_sniper?: boolean
}

export interface MuteHit {
  word: string
  start: number
  end: number
}

export interface ModelCatalogItem {
  id: string
  kind: 'whisper' | 'cinema_dnr' | 'music_vocal' | 'htdemucs' | 'aligner' | 'translator' | 'vision' | string
  engine_id?: string
  name: string
  repo_id: string
  description: string
  benchmark?: string
  recommended_for?: string
  pros?: string[]
  cons?: string[]
  est_size_mb: number
  installed: boolean
  size_mb: number
  path: string
}

export interface SeparatorEngineInfo {
  id: string
  name: string
  short_name: string
  category: 'cinema_dnr' | 'music_vocal' | 'htdemucs' | string
  model_id: string
  benchmark: string
  recommended_for: string
  description: string
  pros: string[]
  cons: string[]
}

export interface ModelCatalogResponse {
  models: ModelCatalogItem[]
  extra_models: ModelCatalogItem[]
  total_cached_mb: number
  whisper_cache_dir: string
  htdemucs_cache_dir: string
  hf_xet_available: boolean
}

export interface ModelDownloadProgress {
  model_id: string
  name: string
  downloaded_mb: number
  total_mb: number
  speed_mbps: number
  pct: number
  eta_sec: number
  hf_xet: boolean
}

export interface BenchmarkResult {
  hardware: {
    cpu_name: string
    cpu_cores: number
    ram_total_gb: number
    ram_free_gb: number
    gpu_name: string
    vram_total_gb: number
    vram_free_gb: number
    cuda_installed: boolean
    ct2_cuda_count: number
    ct2_cuda_types: string[]
    htdemucs_available: boolean
    htdemucs_cuda: boolean
    hf_xet_available: boolean
  }
  stft_realtime_x: number
  ffmpeg_realtime_x: number
  benchmark_model: string
  whisper_realtime_x: number
  est_2hr_movie_min: number
  note: string
  tier: string
  compute_type: string
  batch_size: number
  recommended: Partial<SettingsMap>
  summary: string
}

export interface JobState {
  busy: boolean
  job_type: string
  current_movie: string
  progress: number
  step: number
  status_text: string
  eta_label: string
  word_counts: Record<string, number>
  detected_mutes: MuteHit[]
  output_file: string
  prompt_redo: number
  batch_index: number
  batch_total: number
  last_error: string
  model_download?: ModelDownloadProgress | null
  benchmark_result?: BenchmarkResult | null
  dubbing_preview_wav?: string
  scene_guard_result?: SceneGuardScanResult | null
  trailer_result?: TrailerStoryboardResult | null
  logs: string[]
  watch_pending: number
}

export interface PhonemeAlignerStatus {
  available: boolean
  runtime_ready: boolean
  model_installed: boolean
  has_cuda: boolean
  gpu_name?: string
  model_path?: string
  engine: string
  model_id: string
}

export interface DubbingLanguage {
  code: string
  name: string
  iso3: string
  flores: string
}

export interface DubbingRuntimeStatus {
  available: boolean
  runtime_installed: boolean
  python_path: string
  venv_dir: string
  has_cuda: boolean
  gpu_name?: string
  nllb?: {
    available: boolean
    ct2_ready: boolean
    model_installed: boolean
    model_dir?: string
    model_id: string
    repo_id: string
  }
  active_separator_id?: string
  active_separator_name?: string
  separator_fallback_note?: string
}

export interface SceneGuardStatus {
  onnx_available: boolean
  video_encoder?: string
  models: Record<string, { available: boolean; path?: string | null }>
  active_nudity_model?: string
}

export type SceneGuardAction = 'box_blur' | 'full_blur' | 'blackout' | 'cut' | 'edl_chapter' | 'dismiss'

export interface SceneGuardScene {
  id: string
  category: 'nudity' | 'violence' | 'strobe' | string
  label: string
  start: number
  end: number
  peak_time: number
  confidence: number
  boxes: number[][]
  thumb_file: string
  action: SceneGuardAction
  mute_audio: boolean
}

export interface SceneGuardScanResult {
  ok: boolean
  video_path: string
  fingerprint: string
  duration: number
  sensitivity: string
  nudity_model_used: string
  frames_scanned: number
  notes: string[]
  scanned_at: string
  scenes: SceneGuardScene[]
}

export type TrailerStyle = 'epic_action' | 'dramatic_story' | 'fast_teaser'
export type TrailerSfxKind = 'none' | 'boom' | 'riser' | 'whoosh'

export interface TrailerClipItem {
  id: string
  kind: 'clip' | 'title_card'
  act: 1 | 2 | 3
  act_label: string
  start: number
  end: number
  duration: number
  score: number
  reason: string
  quote: string
  thumb_file: string
  title_text: string
  subtitle_text: string
  sfx: TrailerSfxKind
}

export interface TrailerStoryboardResult {
  ok: boolean
  video_path: string
  fingerprint: string
  duration: number
  width: number
  height: number
  has_audio: boolean
  style: TrailerStyle
  target_duration: number
  spoiler_safe: boolean
  title_text: string
  tagline_text: string
  dialogue_source: string
  notes: string[]
  clips: TrailerClipItem[]
  analyzed_at: string
}

export interface HealthInfo {
  version: string
  ffmpeg: {
    ffmpeg?: boolean
    ffprobe?: boolean
    ffplay?: boolean
    ffmpeg_path?: string
    version?: string
  } | boolean
  cuda_installed: boolean
  htdemucs: {
    available: boolean
    has_cuda?: boolean
    gpu_name?: string
    python_path?: string
    cache_dir?: string
    base_model_path?: string
    ft_vocals_model_path?: string
    engines?: Record<
      string,
      {
        available: boolean
        model_path?: string | null
        ft_model_path?: string | null
        config_path?: string | null
      }
    >
  }
  phoneme_aligner?: PhonemeAlignerStatus
  dubbing?: DubbingRuntimeStatus
  scene_guard?: SceneGuardStatus
  busy: boolean
}

export interface RuntimeStatus {
  cuda_installed: boolean
  cuda_dir: string
  htdemucs: HealthInfo['htdemucs']
  phoneme_aligner?: PhonemeAlignerStatus
  dubbing?: DubbingRuntimeStatus
  scene_guard?: SceneGuardStatus
  separator_engines?: SeparatorEngineInfo[]
  whisper_models: { id: string; path: string; size_mb: number }[]
  hf_cache_dirs: string[]
}

export interface SettingsMap {
  [key: string]: any
  filter_words: string[]
  clean_words: string[]
  dreamclean_words: string[]
  custom_presets: Record<string, string[]>
  whisper_model: string
  model_cache_dir: string
  htdemucs_cache_dir: string
  demucs_python_path: string
  initial_prompt: string
  fuzzy_matching: boolean
  fuzzy_threshold: number
  language: string
  speech_capture_mode: string
  dialogue_boost: boolean
  vocal_separation: boolean
  vocal_only_mute: boolean
  vocal_separator_engine?: string
  surgical_phoneme_dip?: boolean
  phoneme_dip_style?: 'phoneme_core' | 'tight_word' | string
  dubbing_python_path?: string
  dubbing_target_lang?: string
  dubbing_exaggeration?: number
  dubbing_cfg_weight?: number
  dubbing_make_default?: boolean
  dubbing_keep_original_audio?: boolean
  center_only_mute: boolean
  fast_htdemucs_gate: boolean
  mute_mode: string
  use_bleep: boolean
  bleep_style: string
  custom_bleep_wav: string
  use_nvenc: boolean
  subtitle_express_mode: boolean
  turbo_sniper_mode: boolean
  enable_verification: boolean
  auto_censor_subtitles: boolean
  hybrid_subtitle_crosscheck: boolean
  export_edl_report: boolean
  allowlist_enabled: boolean
  allowlist_phrases: string[]
  start_padding: number
  end_padding: number
  fade_duration: number
  audio_backup_enabled: boolean
  audio_backup_dir: string
  keep_other_audio_tracks: boolean
  keep_original_selected_track: boolean
  keep_subtitles: boolean
  watch_folder: string
  watch_folder_enabled: boolean
  plex_url: string
  plex_token: string
  jellyfin_url: string
  jellyfin_api_key: string
  discord_webhook: string
  log_format: string
  view_mode: string
  theme: string
  wizard_completed: boolean
}

export interface UpdateInfo {
  current_version: string
  latest_version: string
  update_available: boolean
  release_date?: string
  notes?: string
  improvements?: string[]
  bug_fixes?: string[]
  download_url?: string
  release_url?: string
  sha256?: string
  error?: string
}

export interface VerifyQueueItem {
  movie: string
  output_file: string
  mutes: MuteHit[]
  edition: string
  audio_track_index?: number
  output_audio_track_index?: number
  approved: boolean
  timestamp: string
}

export interface TranscriptMatch {
  word: string
  start: number
  end: number
  context: string
}

export interface RenamerSearchResult {
  id: string | number
  name: string
  year?: string
  poster?: string
}

export interface AlignPreviewRow {
  index: number
  orig_start: string
  orig_end: string
  new_start: string
  new_end: string
  text: string
}

declare global {
  interface Window {
    pywebview?: {
      api: {
        get_auth_token: () => Promise<string>
        pick_files: (title?: string, fileTypes?: string[], allowMultiple?: boolean) => Promise<string[]>
        pick_folder: (title?: string) => Promise<string>
        pick_save_file: (defaultName?: string, fileTypes?: string[]) => Promise<string>
        reveal_in_explorer: (path: string) => Promise<boolean>
        open_path: (path: string) => Promise<boolean>
        open_url: (url: string) => Promise<boolean>
      }
    }
  }
}
