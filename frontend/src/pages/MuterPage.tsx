import { useMemo, useState } from 'react'
import {
  AudioWaveform,
  Check,
  CheckCircle2,
  Cpu,
  Crosshair,
  Film,
  FolderOpen,
  FolderPlus,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  Save,
  Search,
  ShieldCheck,
  Sparkles,
  Square,
  Subtitles,
  Trash2,
  Upload,
  Volume2,
  VolumeX,
  Zap,
} from 'lucide-react'
import { Toggle } from '../components/Toggle'
import {
  basename,
  nativeOpenPath,
  nativePickFiles,
  nativePickFolder,
  nativeReveal,
  resolveSeparatorFallbackLabel,
} from '../lib/api'
import { useCensorPreview } from '../lib/audioPreview'
import type { HealthInfo, JobState, MediaProbe, SettingsMap } from '../lib/types'

interface MuterPageProps {
  health: HealthInfo | null
  settings: SettingsMap | null
  presets: Record<string, string[]>
  job: JobState
  media: MediaProbe | null
  queue: string[]
  selectedTrack: number
  selectedWords: string[]
  activePreset: string
  versionTracks: string[]
  onLoadMovie: (path: string) => void
  onAddQueue: (paths: string[]) => void
  onRemoveQueueItem: (path: string) => void
  onClearQueue: () => void
  onSelectTrack: (idx: number) => void
  onSelectPreset: (name: string) => void
  onToggleWord: (word: string) => void
  onSetWords: (words: string[]) => void
  onSavePreset: (name: string, words: string[]) => void
  onToggleVersionTrack: (name: string) => void
  onUpdateSetting: (updates: Partial<SettingsMap>) => void
  onAnalyze: (force?: boolean) => void
  onMute: () => void
  onCancel: () => void
  onOpenVerify: () => void
  onScanFolder: (folder: string) => Promise<void>
}

const STEPS = [
  { id: 1, label: 'Extract' },
  { id: 2, label: 'Transcribe' },
  { id: 3, label: 'Mute' },
  { id: 4, label: 'Verify' },
]

const MUTE_MODES = [
  { value: 'silence', label: 'Silence' },
  { value: 'reverse', label: 'Reverse-Vocal' },
  { value: 'muffle', label: '350 Hz Muffle' },
  { value: 'bleep', label: '1 kHz Bleep' },
  { value: 'soft_chime', label: 'Soft Chime' },
  { value: 'custom_wav', label: 'Custom .WAV' },
]

export function MuterPage({
  health,
  settings,
  presets,
  job,
  media,
  queue,
  selectedTrack,
  selectedWords,
  activePreset,
  versionTracks,
  onLoadMovie,
  onAddQueue,
  onRemoveQueueItem,
  onClearQueue,
  onSelectTrack,
  onSelectPreset,
  onToggleWord,
  onSetWords,
  onSavePreset,
  onToggleVersionTrack,
  onUpdateSetting,
  onAnalyze,
  onMute,
  onCancel,
  onOpenVerify,
  onScanFolder,
}: MuterPageProps) {
  const [dragActive, setDragActive] = useState(false)
  const [savingPreset, setSavingPreset] = useState(false)
  const [newPresetName, setNewPresetName] = useState('')
  const [wordFilter, setWordFilter] = useState('')
  const [previewNote, setPreviewNote] = useState('')
  const preview = useCensorPreview((msg) => setPreviewNote(msg))

  const handlePreviewCurrentEffect = () => {
    const mode = settings?.mute_mode || 'silence'
    setPreviewNote('')
    if (mode === 'silence') {
      setPreviewNote('Silence mutes flagged words cleanly to 0 dB (silent drop).')
    } else if (mode === 'custom_wav' && !(settings?.custom_bleep_wav || '').trim()) {
      setPreviewNote('Select a custom .WAV file in Settings → Audio & Output first.')
      return
    }
    preview.togglePlay('muter_effect', {
      effect: mode,
      bleepStyle: mode === 'bleep' ? '1000hz' : settings?.bleep_style,
      customWav: settings?.custom_bleep_wav,
    })
  }

  const wordCounts = useMemo(() => {
    if (Object.keys(job.word_counts).length > 0) return job.word_counts
    return media?.cached_word_counts || {}
  }, [job.word_counts, media?.cached_word_counts])

  const allWords = useMemo(() => {
    const s = new Set<string>(settings?.filter_words || [])
    Object.keys(wordCounts).forEach((w) => s.add(w))
    selectedWords.forEach((w) => s.add(w))
    return Array.from(s).sort(
      (a, b) => (wordCounts[b] || 0) - (wordCounts[a] || 0) || a.localeCompare(b)
    )
  }, [settings?.filter_words, wordCounts, selectedWords])

  const visibleWords = useMemo(() => {
    const q = wordFilter.trim().toLowerCase()
    if (!q) return allWords
    return allWords.filter((w) => w.toLowerCase().includes(q))
  }, [allWords, wordFilter])

  const totalSelectedHits = useMemo(
    () => selectedWords.reduce((acc, w) => acc + (wordCounts[w] || 0), 0),
    [selectedWords, wordCounts]
  )

  const hasTranscript = Boolean(
    media?.has_cached_transcript || Object.keys(job.word_counts).length > 0
  )

  const SEP_ENGINE_LABELS: Record<string, string> = {
    bandit_dnr: 'Cinema DnR (Bandit-64)',
    dbs_tiger_dnr: 'Cinema DnR (DBS-TIGER)',
    bs_roformer: 'BS-RoFormer',
    mel_band_roformer: 'Mel-Band RoFormer',
    htdemucs: 'HTDemucs AI',
  }
  const activeSepEngine = (settings?.vocal_separator_engine || 'htdemucs').toLowerCase()
  const activeSepLabel = SEP_ENGINE_LABELS[activeSepEngine] || 'HTDemucs AI'
  const sepEngineMap = health?.htdemucs?.engines || {}
  const activeSepAvailable =
    activeSepEngine === 'htdemucs'
      ? Boolean(health?.htdemucs?.available)
      : Boolean(sepEngineMap[activeSepEngine]?.available)

  const audioMode: 'htdemucs' | 'standard' | 'center' = settings?.vocal_only_mute
    ? 'htdemucs'
    : settings?.center_only_mute
      ? 'center'
      : 'standard'

  const audioModeLabel =
    audioMode === 'htdemucs'
      ? `${activeSepLabel} Vocal-Only`
      : audioMode === 'center'
        ? 'Center-Only (5.1)'
        : 'Standard FFmpeg'

  const setAudioMode = (mode: 'htdemucs' | 'standard' | 'center') => {
    if (mode === 'htdemucs') {
      onUpdateSetting({ vocal_only_mute: true, vocal_separation: true, center_only_mute: false })
    } else if (mode === 'center') {
      onUpdateSetting({ vocal_only_mute: false, center_only_mute: true })
    } else {
      onUpdateSetting({ vocal_only_mute: false, center_only_mute: false })
    }
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragActive(false)
    const files = Array.from(e.dataTransfer.files || [])
    const paths = files
      .map((f: any) => f.pywebviewFullPath || f.path || '')
      .filter(Boolean)
    if (paths.length === 1) {
      onLoadMovie(paths[0])
    } else if (paths.length > 1) {
      onLoadMovie(paths[0])
      onAddQueue(paths.slice(1))
    }
  }

  const handleBrowseFiles = async () => {
    const picked = await nativePickFiles(
      'Select Movie(s)',
      ['Video Files (*.mkv;*.mp4;*.avi;*.mov;*.m4v;*.ts;*.wmv)', 'All Files (*.*)'],
      true
    )
    if (picked.length > 0) {
      onLoadMovie(picked[0])
      if (picked.length > 1) onAddQueue(picked.slice(1))
    }
  }

  const handleBrowseFolder = async () => {
    const folder = await nativePickFolder('Scan Folder for Videos')
    if (folder) await onScanFolder(folder)
  }

  const confirmSavePreset = () => {
    const name = newPresetName.trim()
    if (!name) return
    onSavePreset(name, selectedWords)
    setNewPresetName('')
    setSavingPreset(false)
  }

  const canMute = Boolean(
    media && hasTranscript && (selectedWords.length > 0 || versionTracks.length > 0) && !job.busy
  )

  const currentMuteModeLabel =
    MUTE_MODES.find((m) => m.value === (settings?.mute_mode || 'silence'))?.label || 'Silence'

  // Focused empty-state landing screen when no movie is loaded
  if (!media) {
    return (
      <div
        className="h-full flex flex-col items-center justify-center p-8 overflow-y-auto"
        onDragOver={(e) => {
          e.preventDefault()
          setDragActive(true)
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={handleDrop}
      >
        <div className="w-full max-w-2xl flex flex-col items-center gap-6">
          <div
            className={`relative w-full rounded-3xl border-2 border-dashed p-12 text-center flex flex-col items-center gap-5 transition duration-200 overflow-hidden ${
              dragActive
                ? 'border-[var(--accent)] bg-[var(--accent)]/10 scale-[1.01]'
                : 'border-[var(--border-strong)] bg-[var(--bg-surface)] hover:border-[var(--accent)]/60'
            }`}
          >
            <div className="pointer-events-none absolute -top-24 left-1/2 -translate-x-1/2 w-96 h-48 rounded-full bg-[var(--accent)]/12 blur-3xl" />

            <div className="relative w-16 h-16 rounded-2xl bg-[var(--accent)]/15 border border-[var(--accent)]/25 text-[var(--accent)] flex items-center justify-center shadow-lg">
              <Upload className="w-7 h-7" />
            </div>

            <div className="relative space-y-2 max-w-md">
              <h1 className="text-2xl font-semibold tracking-tight">
                Drop a movie or episode to clean
              </h1>
              <p className="text-sm text-[var(--text-muted)] leading-relaxed">
                100% local AI detection and vocal-only censoring for MKV, MP4, AVI, MOV, M4V, and TS files.
              </p>
            </div>

            <div className="relative flex items-center gap-3 pt-1 flex-wrap justify-center">
              <button
                type="button"
                onClick={handleBrowseFiles}
                className="flex items-center gap-2.5 h-11 px-6 rounded-xl text-sm font-semibold bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] shadow-lg shadow-[var(--accent)]/20 transition cursor-pointer"
              >
                <Film className="w-4 h-4" />
                Browse Video
              </button>
              <button
                type="button"
                onClick={handleBrowseFolder}
                className="flex items-center gap-2.5 h-11 px-6 rounded-xl text-sm font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] transition cursor-pointer"
              >
                <FolderPlus className="w-4 h-4" />
                Scan Folder
              </button>
            </div>
          </div>

          {/* Subtle status summary bar */}
          <div className="w-full rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]/80 px-5 py-3.5 flex items-center justify-between gap-4 flex-wrap text-[13px]">
            <div className="flex items-center gap-5 flex-wrap text-[var(--text-muted)]">
              <span className="inline-flex items-center gap-2">
                <Cpu className="w-4 h-4 text-[var(--accent)]" />
                <span className="text-[var(--text-primary)] font-medium">
                  {settings?.whisper_model || 'base.en'}
                </span>
              </span>
              <span className="inline-flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-[#c084fc]" />
                <span className="text-[var(--text-primary)] font-medium">{audioModeLabel}</span>
              </span>
              <span className="inline-flex items-center gap-2">
                <VolumeX className="w-4 h-4 text-[var(--success)]" />
                <span className="text-[var(--text-primary)] font-medium">{currentMuteModeLabel}</span>
              </span>
            </div>

            <button
              type="button"
              onClick={onOpenVerify}
              className="inline-flex items-center gap-1.5 text-[13px] font-medium text-[var(--accent)] hover:underline cursor-pointer"
            >
              <AudioWaveform className="w-4 h-4" />
              Open Verify Studio
            </button>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div
      className="h-full overflow-y-auto"
      onDragOver={(e) => {
        e.preventDefault()
        setDragActive(true)
      }}
      onDragLeave={() => setDragActive(false)}
      onDrop={handleDrop}
    >
      <div className="max-w-[1440px] mx-auto w-full flex flex-col gap-5 p-6">
        {/* Rich Top Media Banner */}
        <div
          className={`rounded-2xl border transition p-5 bg-[var(--bg-surface)] flex flex-wrap items-center justify-between gap-4 ${
            dragActive
              ? 'border-[var(--accent)] ring-2 ring-[var(--accent)]/30'
              : 'border-[var(--border-subtle)]'
          }`}
        >
          <div className="flex items-center gap-4 min-w-0 flex-1">
            <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-[var(--accent)]/25 to-[#7e22ce]/30 border border-white/10 flex items-center justify-center shrink-0">
              <Film className="w-6 h-6 text-[var(--accent)]" />
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-2.5 flex-wrap">
                <h1 className="text-lg font-bold tracking-tight truncate">
                  {media.clean_title || media.filename}
                </h1>
                {hasTranscript && (
                  <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-[var(--success)]/15 text-[var(--success)]">
                    {media.transcript_is_sniper ? (
                      <Crosshair className="w-3.5 h-3.5" />
                    ) : media.transcript_is_express ? (
                      <Zap className="w-3.5 h-3.5" />
                    ) : (
                      <CheckCircle2 className="w-3.5 h-3.5" />
                    )}
                    {media.transcript_is_sniper
                      ? 'Sniper Transcript'
                      : media.transcript_is_express
                        ? 'Express Transcript'
                        : 'Transcript Ready'}
                  </span>
                )}
              </div>
              <div className="flex items-center gap-2 text-xs text-[var(--text-secondary)] mt-2 flex-wrap">
                <span className="px-2 py-0.5 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-subtle)]">
                  {media.video_res}
                </span>
                <span className="px-2 py-0.5 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-subtle)]">
                  {media.video_codec}
                </span>
                <span className="px-2 py-0.5 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-subtle)]">
                  {media.duration_str}
                </span>
                <span className="px-2 py-0.5 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-subtle)]">
                  {media.size_mb >= 1024
                    ? `${(media.size_mb / 1024).toFixed(2)} GB`
                    : `${media.size_mb} MB`}
                </span>
                {media.subtitle_streams.length > 0 && (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-subtle)]">
                    <Subtitles className="w-3 h-3 text-[var(--accent)]" />
                    {media.subtitle_streams.length} sub{media.subtitle_streams.length === 1 ? '' : 's'}
                  </span>
                )}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2.5 flex-wrap">
            {media.audio_tracks.length > 0 && (
              <select
                value={selectedTrack}
                onChange={(e) => onSelectTrack(Number(e.target.value))}
                disabled={job.busy}
                className="h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-[13px] max-w-[300px]"
                title="Select audio track to analyze and clean"
              >
                {media.audio_tracks.map((t) => (
                  <option key={t.audio_index} value={t.audio_index}>
                    Track {t.audio_index}: {t.language || t.lang_code || 'Unknown'} · {t.codec || ''}{' '}
                    {t.channels_desc || ''}
                    {t.is_default ? ' (Default)' : ''}
                  </option>
                ))}
              </select>
            )}
            <button
              type="button"
              onClick={handleBrowseFiles}
              disabled={job.busy}
              className="h-10 px-4 rounded-xl text-sm font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] disabled:opacity-40 cursor-pointer"
            >
              Change
            </button>
            <button
              type="button"
              onClick={handleBrowseFolder}
              disabled={job.busy}
              className="h-10 px-4 rounded-xl text-sm font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] disabled:opacity-40 cursor-pointer"
            >
              + Folder
            </button>
          </div>
        </div>

        {/* Balanced 2-Column Workspace */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* Left Column */}
          <div className="lg:col-span-7 flex flex-col gap-5">
            {/* Target Words & Presets */}
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 flex flex-col gap-4">
              <div className="flex items-center justify-between gap-3 flex-wrap">
                <div className="flex items-center gap-2.5">
                  <h2 className="text-sm font-semibold">Target Words & Presets</h2>
                  <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-[var(--accent)]/15 text-[var(--accent)] tabular-nums">
                    {selectedWords.length} selected
                    {hasTranscript ? ` · ${totalSelectedHits} hits` : ''}
                  </span>
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => onSetWords(allWords)}
                    className="h-8 px-3 rounded-lg text-xs font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] cursor-pointer"
                  >
                    Select All
                  </button>
                  <button
                    type="button"
                    onClick={() => onSetWords([])}
                    className="h-8 px-3 rounded-lg text-xs font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] cursor-pointer"
                  >
                    Clear
                  </button>
                  <button
                    type="button"
                    onClick={() => setSavingPreset((s) => !s)}
                    className="h-8 px-3 rounded-lg text-xs font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] flex items-center gap-1.5 cursor-pointer"
                    title="Save current word list as preset"
                  >
                    <Save className="w-3.5 h-3.5" />
                    Save Preset
                  </button>
                </div>
              </div>

              {/* Preset quick-pills + search filter */}
              <div className="flex items-center justify-between gap-3 flex-wrap">
                <div className="flex items-center gap-1.5 flex-wrap">
                  {Object.keys(presets).map((name) => {
                    const active = activePreset === name
                    return (
                      <button
                        type="button"
                        key={name}
                        onClick={() => onSelectPreset(name)}
                        className={`h-8 px-3 rounded-lg text-xs font-semibold border transition cursor-pointer ${
                          active
                            ? 'bg-[var(--accent)] border-[var(--accent)] text-white'
                            : 'bg-[var(--bg-elevated)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
                        }`}
                      >
                        {name}
                      </button>
                    )
                  })}
                  {activePreset === 'Custom' && (
                    <span className="h-8 px-3 inline-flex items-center rounded-lg text-xs font-semibold bg-[#a855f7]/20 border border-[#a855f7]/50 text-[#d8b4fe]">
                      Custom
                    </span>
                  )}
                </div>

                <div className="relative min-w-[180px]">
                  <Search className="w-3.5 h-3.5 text-[var(--text-muted)] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    type="text"
                    value={wordFilter}
                    onChange={(e) => setWordFilter(e.target.value)}
                    placeholder="Filter words..."
                    className="h-8 w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] pl-8 pr-3 text-xs"
                  />
                </div>
              </div>

              {savingPreset && (
                <div className="flex items-center gap-2 p-2.5 rounded-xl bg-[var(--bg-elevated)]/70 border border-[var(--border-subtle)]">
                  <input
                    type="text"
                    value={newPresetName}
                    onChange={(e) => setNewPresetName(e.target.value)}
                    onKeyDown={(e) => e.key === 'Enter' && confirmSavePreset()}
                    placeholder="New preset name (e.g. Family Night)..."
                    className="flex-1 h-9 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-subtle)] px-3 text-sm"
                  />
                  <button
                    type="button"
                    onClick={confirmSavePreset}
                    className="h-9 px-4 rounded-lg text-sm font-semibold bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] cursor-pointer"
                  >
                    Save
                  </button>
                </div>
              )}

              <div className="flex flex-wrap gap-2 max-h-64 overflow-y-auto pr-1">
                {visibleWords.length === 0 ? (
                  <p className="text-sm text-[var(--text-muted)] italic py-4">
                    No words match "{wordFilter}".
                  </p>
                ) : (
                  visibleWords.map((word) => {
                    const active = selectedWords.includes(word)
                    const cnt = wordCounts[word] ?? 0
                    const zeroInMovie = hasTranscript && cnt === 0
                    return (
                      <button
                        type="button"
                        key={word}
                        onClick={() => onToggleWord(word)}
                        className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-xl text-[13px] font-medium border transition cursor-pointer ${
                          active
                            ? 'bg-[var(--accent)]/20 border-[var(--accent)] text-white'
                            : zeroInMovie
                              ? 'bg-[var(--bg-elevated)]/30 border-[var(--border-subtle)]/70 text-[var(--text-muted)]/60 hover:text-[var(--text-secondary)]'
                              : 'bg-[var(--bg-elevated)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-white'
                        }`}
                      >
                        <span>{word}</span>
                        {hasTranscript && (
                          <span
                            className={`text-[11px] px-1.5 py-0.5 rounded-md tabular-nums leading-none ${
                              cnt > 0
                                ? active
                                  ? 'bg-[var(--accent)] text-white'
                                  : 'bg-white/12 text-white'
                                : 'bg-white/5 text-[var(--text-muted)]/60'
                            }`}
                          >
                            {cnt}
                          </span>
                        )}
                      </button>
                    )
                  })
                )}
              </div>

              {/* Multi-Version Output Tracks */}
              <div className="pt-3.5 border-t border-[var(--border-subtle)] flex items-center gap-2 flex-wrap">
                <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--text-muted)] mr-1">
                  <Layers className="w-4 h-4" />
                  Multi-version tracks:
                </span>
                {Object.keys(presets).map((name) => {
                  const on = versionTracks.includes(name)
                  return (
                    <button
                      type="button"
                      key={name}
                      onClick={() => onToggleVersionTrack(name)}
                      className={`px-3 py-1 rounded-lg text-xs font-medium border transition cursor-pointer ${
                        on
                          ? 'border-[var(--success)] bg-[var(--success)]/15 text-[var(--success)]'
                          : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 text-[var(--text-muted)] hover:text-white'
                      }`}
                    >
                      {on ? '✓ ' : ''}
                      {name}
                    </button>
                  )
                })}
              </div>
            </div>

            {/* Audio Censor Engine + Quick Effect Picker */}
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
              <div className="flex items-center justify-between gap-3 flex-wrap">
                <h2 className="text-sm font-semibold">Audio Censor Engine</h2>
                <div className="flex items-center gap-2">
                  <span className="text-xs text-[var(--text-muted)]">Censor effect:</span>
                  <select
                    value={settings?.mute_mode || 'silence'}
                    onChange={(e) => {
                      preview.stop()
                      setPreviewNote('')
                      onUpdateSetting({ mute_mode: e.target.value })
                    }}
                    disabled={job.busy}
                    className="h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-[13px]"
                  >
                    {MUTE_MODES.map((m) => (
                      <option key={m.value} value={m.value}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    title="Preview selected censor effect"
                    aria-label="Preview selected censor effect"
                    onClick={handlePreviewCurrentEffect}
                    className={`h-9 w-9 rounded-lg inline-flex items-center justify-center border shrink-0 transition cursor-pointer ${
                      preview.playingKey === 'muter_effect'
                        ? 'bg-[var(--danger)] border-[var(--danger)] text-white'
                        : 'bg-[var(--bg-elevated)] border-[var(--border-subtle)] hover:bg-[var(--accent)] hover:border-[var(--accent)] hover:text-white'
                    }`}
                  >
                    {preview.playingKey === 'muter_effect' ? (
                      <Square className="w-3.5 h-3.5 fill-current" />
                    ) : (
                      <Play className="w-3.5 h-3.5 fill-current" />
                    )}
                  </button>
                </div>
              </div>
              {previewNote && (
                <p className="text-xs text-[var(--text-muted)] bg-[var(--bg-elevated)]/60 border border-[var(--border-subtle)] rounded-lg px-3 py-1.5">
                  {previewNote}
                </p>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <button
                  type="button"
                  onClick={() => setAudioMode('htdemucs')}
                  disabled={job.busy}
                  className={`rounded-xl border p-4 text-left transition cursor-pointer ${
                    audioMode === 'htdemucs'
                      ? 'border-[#a855f7] bg-[#a855f7]/12 shadow-sm'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  <div className="flex items-center gap-2 text-sm font-semibold">
                    <Sparkles className="w-4 h-4 text-[#c084fc]" />
                    <span className="truncate">{activeSepLabel}</span>
                  </div>
                  <p className="text-xs text-[var(--text-muted)] mt-1.5 leading-relaxed">
                    {activeSepEngine === 'bandit_dnr' || activeSepEngine === 'dbs_tiger_dnr'
                      ? '3-stem film/TV dialogue isolation; keeps music & SFX intact.'
                      : 'Vocal-only muting; keeps music and sound effects intact.'}
                  </p>
                </button>

                <button
                  type="button"
                  onClick={() => setAudioMode('standard')}
                  disabled={job.busy}
                  className={`rounded-xl border p-4 text-left transition cursor-pointer ${
                    audioMode === 'standard'
                      ? 'border-[var(--accent)] bg-[var(--accent)]/12 shadow-sm'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  <div className="flex items-center gap-2 text-sm font-semibold">
                    <VolumeX className="w-4 h-4 text-[var(--accent)]" />
                    Standard FFmpeg
                  </div>
                  <p className="text-xs text-[var(--text-muted)] mt-1.5 leading-relaxed">
                    Fast full-channel mute, bleep, chime, or muffle.
                  </p>
                </button>

                <button
                  type="button"
                  onClick={() => setAudioMode('center')}
                  disabled={job.busy}
                  className={`rounded-xl border p-4 text-left transition cursor-pointer ${
                    audioMode === 'center'
                      ? 'border-[var(--success)] bg-[var(--success)]/12 shadow-sm'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  <div className="flex items-center gap-2 text-sm font-semibold">
                    <Volume2 className="w-4 h-4 text-[var(--success)]" />
                    Center-Only (5.1)
                  </div>
                  <p className="text-xs text-[var(--text-muted)] mt-1.5 leading-relaxed">
                    Mutes only the FC dialogue channel on surround audio.
                  </p>
                </button>
              </div>

              {audioMode === 'htdemucs' && (
                <div className="flex items-center justify-between gap-3 flex-wrap rounded-xl bg-[var(--bg-elevated)]/55 border border-[var(--border-subtle)] px-3.5 py-2.5">
                  <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
                    <Sparkles className="w-3.5 h-3.5 text-[#c084fc]" />
                    <span className="font-medium text-[var(--text-primary)]">AI Separation Model</span>
                  </div>
                  <select
                    value={activeSepEngine}
                    disabled={job.busy}
                    onChange={(e) => onUpdateSetting({ vocal_separator_engine: e.target.value })}
                    className="h-8 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-subtle)] px-2.5 text-xs"
                  >
                    {(['bandit_dnr', 'dbs_tiger_dnr', 'bs_roformer', 'mel_band_roformer', 'htdemucs'] as const).map(
                      (eid) => {
                        const cached = Boolean(sepEngineMap[eid]?.available)
                        const tag =
                          eid === 'htdemucs'
                            ? cached
                              ? 'Cached'
                              : 'Built-in'
                            : cached
                              ? 'Cached'
                              : 'Download in Settings'
                        return (
                          <option key={eid} value={eid}>
                            {SEP_ENGINE_LABELS[eid]} ({tag})
                          </option>
                        )
                      }
                    )}
                  </select>
                </div>
              )}

              {audioMode === 'htdemucs' && !health?.htdemucs?.available && (
                <p className="text-xs text-[var(--warning)] bg-[var(--warning)]/10 border border-[var(--warning)]/25 rounded-xl px-4 py-2.5 leading-relaxed">
                  AI separation runtime is not installed yet — install it in Settings → AI & Runtimes, or runs will fall back to Standard FFmpeg.
                </p>
              )}

              {audioMode === 'htdemucs' && health?.htdemucs?.available && activeSepEngine !== 'htdemucs' && !activeSepAvailable && (
                <p className="text-xs text-[var(--warning)] bg-[var(--warning)]/10 border border-[var(--warning)]/25 rounded-xl px-4 py-2.5 leading-relaxed">
                  {activeSepLabel} is not downloaded yet — runs will fall back to{' '}
                  {resolveSeparatorFallbackLabel(activeSepEngine, activeSepEngine, sepEngineMap)}{' '}
                  until you download it in Settings → AI & Runtimes.
                </p>
              )}

              <div className="flex items-center justify-between gap-3 flex-wrap rounded-xl bg-[var(--bg-elevated)]/55 border border-[var(--border-subtle)] px-3.5 py-2.5">
                <div className="flex items-center gap-2.5 min-w-0">
                  <AudioWaveform className="w-3.5 h-3.5 text-[var(--accent)] shrink-0" />
                  <div className="min-w-0">
                    <div className="text-xs font-medium text-[var(--text-primary)]">
                      Surgical Phoneme Dip (20 ms CTC)
                    </div>
                    <div className="text-[11px] text-[var(--text-muted)]">
                      Snaps mute edges to exact spoken phonemes
                    </div>
                  </div>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  {Boolean(settings?.surgical_phoneme_dip) && (
                    <select
                      aria-label="Phoneme dip style"
                      value={settings?.phoneme_dip_style || 'phoneme_core'}
                      disabled={job.busy}
                      onChange={(e) => onUpdateSetting({ phoneme_dip_style: e.target.value })}
                      className="h-8 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-subtle)] px-2.5 text-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
                    >
                      <option value="phoneme_core">Phoneme Dip</option>
                      <option value="tight_word">Word Snap</option>
                    </select>
                  )}
                  <button
                    type="button"
                    role="switch"
                    aria-label="Toggle Surgical Phoneme Dip"
                    aria-checked={Boolean(settings?.surgical_phoneme_dip)}
                    disabled={job.busy}
                    onClick={() =>
                      onUpdateSetting({
                        surgical_phoneme_dip: !Boolean(settings?.surgical_phoneme_dip),
                      })
                    }
                    className={`relative inline-flex h-6 w-11 shrink-0 items-center rounded-full transition-colors duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] disabled:opacity-40 cursor-pointer ${
                      settings?.surgical_phoneme_dip ? 'bg-[var(--accent)]' : 'bg-[#2e3444]'
                    }`}
                  >
                    <span
                      className={`inline-block h-4 w-4 transform rounded-full bg-white shadow transition-transform duration-200 ${
                        settings?.surgical_phoneme_dip ? 'translate-x-6' : 'translate-x-1'
                      }`}
                    />
                  </button>
                </div>
              </div>

              {Boolean(settings?.surgical_phoneme_dip) && !health?.phoneme_aligner?.available && (
                <p className="text-xs text-[var(--warning)] bg-[var(--warning)]/10 border border-[var(--warning)]/25 rounded-xl px-4 py-2.5 leading-relaxed">
                  MMS-300M Forced Aligner is not installed yet — runs will use standard Whisper timing until you download it in Settings → AI & Runtimes.
                </p>
              )}
            </div>
          </div>

          {/* Right Column */}
          <div className="lg:col-span-5 flex flex-col gap-5">
            {/* Pipeline & Run Card */}
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-5">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold">Pipeline & Run</h2>
                <span className="text-xs font-semibold text-[var(--accent)] tabular-nums">
                  {job.busy ? `${job.progress}%` : hasTranscript ? 'Ready to Mute' : 'Ready'}
                </span>
              </div>

              {/* 4-Step Horizontal Stepper */}
              <div className="grid grid-cols-4 gap-2">
                {STEPS.map((s) => {
                  const done =
                    (!job.busy && hasTranscript && s.id <= 2) ||
                    job.step > s.id ||
                    (!job.busy && Boolean(job.output_file))
                  const active = job.busy && job.step === s.id
                  return (
                    <div key={s.id} className="flex flex-col items-center gap-1.5 text-center">
                      <div
                        className={`w-8 h-8 rounded-full flex items-center justify-center text-xs font-bold border transition ${
                          active
                            ? 'border-[var(--accent)] bg-[var(--accent)] text-white shadow-md shadow-[var(--accent)]/30'
                            : done
                              ? 'border-[var(--success)] bg-[var(--success)]/15 text-[var(--success)]'
                              : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-muted)]'
                        }`}
                      >
                        {done && !active ? <Check className="w-4 h-4" /> : s.id}
                      </div>
                      <span
                        className={`text-[11.5px] font-medium ${
                          active || done ? 'text-[var(--text-primary)]' : 'text-[var(--text-muted)]'
                        }`}
                      >
                        {s.label}
                      </span>
                    </div>
                  )
                })}
              </div>

              {/* Progress Bar */}
              <div className="space-y-2">
                <div className="h-3 rounded-full bg-[var(--bg-elevated)] overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-[width] duration-300 ${
                      job.busy
                        ? 'bg-[var(--accent)]'
                        : job.output_file
                          ? 'bg-[var(--success)]'
                          : 'bg-[var(--accent)]/35'
                    }`}
                    style={{ width: `${job.busy ? Math.max(3, job.progress) : job.progress}%` }}
                  />
                </div>
                <div className="flex items-center justify-between text-xs text-[var(--text-muted)]">
                  <span className="truncate">{job.status_text}</span>
                  <span className="tabular-nums shrink-0 ml-2 font-medium">{job.eta_label}</span>
                </div>
              </div>

              {/* Speed Modes: Express Mode + Two-Stage Sniper */}
              <div className="rounded-xl bg-[var(--bg-elevated)]/65 border border-[var(--border-subtle)] px-3.5 py-2.5 space-y-2.5">
                <Toggle
                  checked={Boolean(settings?.subtitle_express_mode)}
                  onChange={(v) => onUpdateSetting({ subtitle_express_mode: v })}
                  disabled={job.busy}
                  label="30s Express Mode"
                  description={
                    media.express_eligible
                      ? `Uses ${media.express_sub_label || media.express_sub_source} subtitles · auto-fallback to full Whisper`
                      : 'No text subtitles found — will automatically use full Whisper'
                  }
                />
                <div className="border-t border-[var(--border-subtle)]/70 pt-2.5">
                  <Toggle
                    checked={Boolean(settings?.turbo_sniper_mode)}
                    onChange={(v) => onUpdateSetting({ turbo_sniper_mode: v })}
                    disabled={job.busy}
                    label="Turbo + large-v3 Sniper (~2 min)"
                    description={
                      settings?.subtitle_express_mode && media.express_eligible
                        ? 'Express Mode runs first; Sniper refines full-audio fallback'
                        : 'Full large-v3-turbo pass + large-v3 sniper pass on hits & low-confidence speech'
                    }
                  />
                </div>
              </div>

              {/* Primary & Secondary Actions */}
              <div className="flex flex-col gap-2.5">
                {job.busy ? (
                  <button
                    type="button"
                    onClick={onCancel}
                    className="w-full h-12 flex items-center justify-center gap-2 rounded-xl text-sm font-semibold bg-[var(--danger)] text-white hover:brightness-110 transition cursor-pointer"
                  >
                    <Square className="w-4 h-4 fill-current" />
                    Cancel Active Job
                  </button>
                ) : (
                  <>
                    {!hasTranscript ? (
                      <button
                        type="button"
                        disabled={!media}
                        onClick={() => onAnalyze(false)}
                        className="w-full h-12 flex items-center justify-center gap-2 rounded-xl text-sm font-semibold bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] shadow-lg shadow-[var(--accent)]/20 disabled:opacity-40 transition cursor-pointer"
                      >
                        {settings?.subtitle_express_mode && media.express_eligible ? (
                          <>
                            <Zap className="w-4 h-4" />
                            Express Analyze (~30s)
                          </>
                        ) : settings?.turbo_sniper_mode ? (
                          <>
                            <Crosshair className="w-4 h-4" />
                            Sniper Analyze (Turbo + large-v3)
                          </>
                        ) : (
                          <>
                            <Play className="w-4 h-4 fill-current" />
                            Analyze Movie (Whisper AI)
                          </>
                        )}
                      </button>
                    ) : (
                      <button
                        type="button"
                        disabled={!canMute}
                        onClick={onMute}
                        className="w-full h-12 flex items-center justify-center gap-2 rounded-xl text-sm font-semibold bg-[var(--success)] text-black hover:brightness-110 shadow-lg shadow-[var(--success)]/15 disabled:opacity-40 transition cursor-pointer"
                      >
                        <ShieldCheck className="w-4 h-4" />
                        {versionTracks.length > 0
                          ? `Mute Movie (${versionTracks.length} Editions)`
                          : `Mute Movie (${totalSelectedHits} Hits)`}
                      </button>
                    )}

                    <div className="grid grid-cols-2 gap-2.5">
                      <button
                        type="button"
                        disabled={!media}
                        onClick={() => onAnalyze(true)}
                        className="h-10 flex items-center justify-center gap-2 rounded-xl text-sm font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] disabled:opacity-40 cursor-pointer"
                      >
                        <RefreshCw className="w-4 h-4" />
                        Re-Analyze
                      </button>
                      <button
                        type="button"
                        onClick={onOpenVerify}
                        className="h-10 flex items-center justify-center gap-2 rounded-xl text-sm font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] cursor-pointer"
                      >
                        <AudioWaveform className="w-4 h-4 text-[var(--accent)]" />
                        Verify Studio
                      </button>
                    </div>
                  </>
                )}
              </div>

              {job.output_file && !job.busy && (
                <div className="rounded-xl border border-[var(--success)]/40 bg-[var(--success)]/10 p-4 space-y-2.5">
                  <div className="flex items-center gap-2 text-sm font-semibold text-[var(--success)]">
                    <CheckCircle2 className="w-4 h-4" />
                    Clean file ready!
                  </div>
                  <div
                    className="text-xs text-[var(--text-secondary)] truncate"
                    title={job.output_file}
                  >
                    {basename(job.output_file)}
                  </div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <button
                      type="button"
                      onClick={() => nativeOpenPath(job.output_file)}
                      className="h-9 px-3.5 inline-flex items-center gap-1.5 rounded-lg text-xs font-semibold bg-[var(--success)] text-black cursor-pointer"
                    >
                      <Play className="w-3.5 h-3.5" /> Play
                    </button>
                    <button
                      type="button"
                      onClick={() => nativeReveal(job.output_file)}
                      className="h-9 px-3.5 inline-flex items-center gap-1.5 rounded-lg text-xs font-medium bg-black/30 hover:bg-black/50 text-white cursor-pointer"
                    >
                      <FolderOpen className="w-3.5 h-3.5" /> Reveal in Explorer
                    </button>
                    <button
                      type="button"
                      onClick={onOpenVerify}
                      className="h-9 px-3.5 inline-flex items-center gap-1.5 rounded-lg text-xs font-medium bg-black/30 hover:bg-black/50 text-white cursor-pointer"
                    >
                      <AudioWaveform className="w-3.5 h-3.5" /> Verify
                    </button>
                  </div>
                </div>
              )}

              {job.busy && job.batch_total > 1 && (
                <div className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
                  <Loader2 className="w-4 h-4 animate-spin text-[var(--accent)]" />
                  Batch file {job.batch_index} of {job.batch_total}
                </div>
              )}
            </div>

            {/* Batch Queue Card */}
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 flex flex-col gap-3">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold">Batch Queue ({queue.length})</h2>
                {queue.length > 0 && (
                  <button
                    type="button"
                    onClick={onClearQueue}
                    className="text-xs text-[var(--text-muted)] hover:text-[var(--danger)] cursor-pointer"
                  >
                    Clear All
                  </button>
                )}
              </div>

              {queue.length === 0 ? (
                <p className="text-xs text-[var(--text-muted)] py-2">
                  Drop multiple videos or click <span className="text-[var(--text-secondary)]">+ Folder</span> to queue a batch.
                </p>
              ) : (
                <div className="space-y-1.5 overflow-y-auto max-h-56 pr-1">
                  {queue.map((p) => (
                    <div
                      key={p}
                      className="flex items-center justify-between gap-2 px-3 py-2 rounded-xl bg-[var(--bg-elevated)]/70 border border-[var(--border-subtle)]/60 text-[13px]"
                    >
                      <button
                        type="button"
                        onClick={() => onLoadMovie(p)}
                        className="truncate text-left flex-1 hover:text-[var(--accent)] cursor-pointer"
                        title={p}
                      >
                        {basename(p)}
                      </button>
                      <button
                        type="button"
                        onClick={() => onRemoveQueueItem(p)}
                        className="p-1 rounded hover:bg-[var(--bg-hover)] text-[var(--text-muted)] hover:text-[var(--danger)] cursor-pointer"
                        title="Remove from queue"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
