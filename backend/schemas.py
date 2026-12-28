"""Pydantic request/response schemas and default settings for the FastAPI backend."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


DEFAULT_FILTER_WORDS = [
    "jesus christ", "oh my god", "jesus", "christ", "god", "goddamn",
]
DEFAULT_CLEAN_WORDS = ["jesus christ", "goddamn"]
DEFAULT_DREAMCLEAN_WORDS = ["jesus", "christ", "god", "oh my god"]
DEFAULT_ALLOWLIST = [
    "god bless", "thank god", "oh my goodness", "hell's kitchen",
    "cockpit", "peacock", "cocktail", "titular", "assassin",
]

DEFAULT_SETTINGS: Dict[str, Any] = {
    "filter_words": list(DEFAULT_FILTER_WORDS),
    "clean_words": list(DEFAULT_CLEAN_WORDS),
    "dreamclean_words": list(DEFAULT_DREAMCLEAN_WORDS),
    "custom_presets": {},
    "whisper_model": "base.en",
    "model_cache_dir": "",
    "htdemucs_cache_dir": "",
    "demucs_python_path": "",
    "initial_prompt": "This audio contains uncensored dialogue with profanity.",
    "fuzzy_matching": True,
    "fuzzy_threshold": 0.82,
    "language": "en",
    "speech_capture_mode": "balanced",
    "dialogue_boost": False,
    "vocal_separation": True,
    "vocal_only_mute": True,
    "vocal_separator_engine": "htdemucs",
    "surgical_phoneme_dip": False,
    "phoneme_dip_style": "phoneme_core",
    "dubbing_python_path": "",
    "dubbing_target_lang": "en",
    "dubbing_exaggeration": 0.5,
    "dubbing_cfg_weight": 0.3,
    "dubbing_make_default": True,
    "dubbing_keep_original_audio": True,
    "center_only_mute": False,
    "fast_htdemucs_gate": False,
    "mute_mode": "silence",
    "use_bleep": False,
    "bleep_style": "1000hz",
    "custom_bleep_wav": "",
    "use_nvenc": False,
    "subtitle_express_mode": False,
    "turbo_sniper_mode": False,
    "enable_verification": False,
    "auto_censor_subtitles": True,
    "hybrid_subtitle_crosscheck": True,
    "export_edl_report": True,
    "allowlist_enabled": True,
    "allowlist_phrases": list(DEFAULT_ALLOWLIST),
    "start_padding": 0.15,
    "end_padding": 0.30,
    "fade_duration": 0.15,
    "audio_backup_enabled": False,
    "audio_backup_dir": "",
    "keep_other_audio_tracks": True,
    "keep_original_selected_track": False,
    "keep_subtitles": True,
    "watch_folder": "",
    "watch_folder_enabled": False,
    "plex_url": "",
    "plex_token": "",
    "jellyfin_url": "",
    "jellyfin_api_key": "",
    "discord_webhook": "",
    "log_format": "txt",
    "view_mode": "modern",
    "theme": "dark_gray",
    "wizard_completed": False,
}


class MediaProbeRequest(BaseModel):
    path: str


class ScanFolderRequest(BaseModel):
    folder: str


class AnalyzeRequest(BaseModel):
    movies: List[str] = Field(..., min_length=1)
    audio_track_index: int = 0
    whisper_model: Optional[str] = None
    series_info: Optional[Dict[str, Any]] = None
    force_reanalyze: bool = False
    express_mode: Optional[bool] = None
    sniper_mode: Optional[bool] = None


class MuteHit(BaseModel):
    word: str
    start: float
    end: float


class VersionTrackSpec(BaseModel):
    name: str
    words: List[str]


class MuteRequest(BaseModel):
    movie: str
    audio_track_index: int = 0
    whisper_model: Optional[str] = None
    words: Optional[List[str]] = None
    edition: Optional[str] = None
    series_info: Optional[Dict[str, Any]] = None
    custom_mutes: Optional[List[MuteHit]] = None
    version_tracks: Optional[List[VersionTrackSpec]] = None
    backup_audio: Optional[bool] = None
    batch_movies: Optional[List[str]] = None
    express_mode: Optional[bool] = None
    sniper_mode: Optional[bool] = None


class TranscriptSearchRequest(BaseModel):
    movie: str
    audio_track_index: int = 0
    query: str


class VerifyApproveRequest(BaseModel):
    movie: str
    approved: bool = True


class SubtitleGenerateRequest(BaseModel):
    files: List[str] = Field(..., min_length=1)
    model_name: str = "medium"
    language: str = "auto"
    task: str = "transcribe"
    format_type: str = "srt"
    suppress_music: bool = True
    smart_padding: bool = True
    max_end_padding: float = 1.2
    initial_prompt: Optional[str] = None
    force_transcribe: bool = False
    vad_filter: bool = True
    vad_threshold: float = 0.45
    no_speech_threshold: float = 0.6
    embed_into_video: bool = False
    custom_output_dir: Optional[str] = None


class SubtitleCensorRequest(BaseModel):
    files: List[str] = Field(..., min_length=1)
    mappings: List[Dict[str, str]]
    output_dir: Optional[str] = None
    preserve_case: bool = True
    remux_video: bool = True
    allowlist_phrases: Optional[List[str]] = None


class SubtitlePresetSaveRequest(BaseModel):
    presets: Dict[str, Any]


class SubtitleAlignPreviewRequest(BaseModel):
    sub_path: str
    offset_sec: float = 0.0
    scale: float = 1.0


class SubtitleAlignAutoRequest(BaseModel):
    sub_path: str
    movie_path: str
    allow_scale: bool = True


class SubtitleAlignSaveRequest(BaseModel):
    sub_path: str
    out_path: str
    offset_sec: float = 0.0
    scale: float = 1.0


class RenamerSearchRequest(BaseModel):
    query: str
    is_movie: bool = False


class RenamerEpisodesRequest(BaseModel):
    show_id: int


class RenamerAutoMatchRequest(BaseModel):
    files: List[str] = Field(..., min_length=1)
    is_movie: bool = True


class RenamerPreviewItem(BaseModel):
    path: str
    show_info: Dict[str, Any]
    episodes_map: Optional[Dict[str, Any]] = None
    target_season: Optional[int] = None
    is_movie: bool = False


class RenamerApplyItem(BaseModel):
    src: str
    dst_name: str
    folder_name: Optional[str] = None


class RenamerApplyRequest(BaseModel):
    items: List[RenamerApplyItem] = Field(..., min_length=1)
    create_subfolders: bool = False


class SettingsUpdateRequest(BaseModel):
    updates: Dict[str, Any]


class PresetSaveRequest(BaseModel):
    name: str
    words: List[str]


class DiscordTestRequest(BaseModel):
    webhook_url: str


class MediaServerTestRequest(BaseModel):
    server_type: str  # "plex" or "jellyfin"
    url: str
    token: str


class UpdateDownloadRequest(BaseModel):
    url: str
    sha256: Optional[str] = None


class OpenPathRequest(BaseModel):
    path: str
    reveal: bool = False


class ModelDownloadRequest(BaseModel):
    model_id: str
    cache_dir: Optional[str] = None


class ModelDeleteRequest(BaseModel):
    model_id: Optional[str] = None
    path: Optional[str] = None


class DubbingRunRequest(BaseModel):
    movie: str
    target_lang: str = "en"
    source_lang: str = "auto"
    script_mode: str = "auto"
    srt_path: Optional[str] = None
    subtitle_stream_index: Optional[int] = None
    audio_track_index: int = 0
    separator_engine: Optional[str] = None
    whisper_model: Optional[str] = None
    exaggeration: float = Field(default=0.5, ge=0.0, le=1.0)
    cfg_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    make_default: bool = True
    keep_original_audio: bool = True
    preview_start_sec: Optional[float] = Field(default=None, ge=0.0)
    preview_duration_sec: float = Field(default=30.0, ge=5.0, le=120.0)


class SceneGuardScanRequest(BaseModel):
    video_path: str
    detect_nudity: bool = True
    detect_violence: bool = True
    detect_strobe: bool = True
    nudity_model: str = "nudenet_320n"
    sensitivity: str = "balanced"
    sample_fps: float = Field(default=1.0, ge=0.25, le=4.0)
    default_action: str = "auto"


class SceneGuardSceneAction(BaseModel):
    id: str
    category: str
    label: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    peak_time: float = Field(default=0.0, ge=0.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    boxes: List[List[float]] = Field(default_factory=list)
    thumb_file: str = ""
    action: str = "full_blur"
    mute_audio: bool = False


class SceneGuardApplyRequest(BaseModel):
    video_path: str
    scenes: List[SceneGuardSceneAction] = Field(default_factory=list)
    output_dir: Optional[str] = None
    export_edl: bool = True
    shift_subtitles: bool = True


class TrailerAnalyzeRequest(BaseModel):
    video_path: str
    style: str = "epic_action"
    target_duration: int = Field(default=60, ge=15, le=180)
    spoiler_safe: bool = True
    title_text: str = ""
    tagline_text: str = "COMING SOON"
    include_title_cards: bool = True
    sfx_enabled: bool = True


class TrailerClipItem(BaseModel):
    id: str
    kind: str = "clip"
    act: int = Field(default=1, ge=1, le=3)
    act_label: str = ""
    start: float = Field(default=0.0, ge=0.0)
    end: float = Field(default=0.0, ge=0.0)
    duration: float = Field(default=3.0, ge=0.4, le=60.0)
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""
    quote: str = ""
    thumb_file: str = ""
    title_text: str = ""
    subtitle_text: str = ""
    sfx: str = "none"


class TrailerRenderRequest(BaseModel):
    video_path: str
    clips: List[TrailerClipItem] = Field(default_factory=list)
    output_dir: Optional[str] = None
    output_format: str = "mp4"
    sfx_enabled: bool = True
    music_path: Optional[str] = None
    music_volume: float = Field(default=0.35, ge=0.0, le=1.0)
    title_text: str = ""
