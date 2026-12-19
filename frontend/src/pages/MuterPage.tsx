import { useMemo, useState } from 'react'
import {
  CheckCircle2,
  FolderOpen,
  Film,
  FolderPlus,
  Loader2,
  Play,
  RefreshCw,
  Save,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Volume2,
  VolumeX,
  AudioWaveform,
  Layers,
} from 'lucide-react'
import { basename, nativeOpenPath, nativePickFiles, nativePickFolder, nativeReveal } from '../lib/api'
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
  { id: 3, label: 'Mute & Remux' },
  { id: 4, label: 'Verify' },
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

  const wordCounts = useMemo(() => {
    if (Object.keys(job.word_counts).length > 0) return job.word_counts
    return media?.cached_word_counts || {}
  }, [job.word_counts, media?.cached_word_counts])

  const allWords = useMemo(() => {
    const s = new Set<string>(settings?.filter_words || [])
    Object.keys(wordCounts).forEach((w) => s.add(w))
    selectedWords.forEach((w) => s.add(w))
    return Array.from(s).sort((a, b) => (wordCounts[b] || 0) - (wordCounts[a] || 0) || a.localeCompare(b))
  }, [settings?.filter_words, wordCounts, selectedWords])

  const totalSelectedHits = useMemo(
    () => selectedWords.reduce((acc, w) => acc + (wordCounts[w] || 0), 0),
    [selectedWords, wordCounts]
  )

  const hasTranscript = Boolean(media?.has_cached_transcript || Object.keys(job.word_counts).length > 0)
  const audioMode: 'htdemucs' | 'standard' | 'center' = settings?.vocal_only_mute
    ? 'htdemucs'
    : settings?.center_only_mute
      ? 'center'
      : 'standard'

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

  const canMute = Boolean(media && hasTranscript && (selectedWords.length > 0 || versionTracks.length > 0) && !job.busy)

  return (
    <div
      className="h-full flex flex-col gap-4 p-5 overflow-y-auto"
      onDragOver={(e) => {
        e.preventDefault()
        setDragActive(true)
      }}
      onDragLeave={() => setDragActive(false)}
      onDrop={handleDrop}
    >
      {/* Compact Media Card / Dropzone */}
      {!media ? (
        <div
          className={`rounded-2xl border-2 border-dashed transition p-7 flex flex-col items-center justify-center text-center gap-3 ${
            dragActive
              ? 'border-[var(--accent)] bg-[var(--accent)]/10'
              : 'border-[var(--border-subtle)] bg-[var(--bg-surface)] hover:border-[#3b4252]'
          }`}
        >
          <div className="w-11 h-11 rounded-2xl bg-[var(--accent)]/15 text-[var(--accent)] flex items-center justify-center">
            <Upload className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-sm font-semibold">Drop a movie or TV episode to get started</h2>
            <p className="text-xs text-[var(--text-muted)] mt-1">
              Supports MKV, MP4, AVI, MOV, M4V, TS · 100% local AI processing
            </p>
          </div>
          <div className="flex items-center gap-2.5 pt-1">
            <button
              onClick={handleBrowseFiles}
              className="flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] transition cursor-pointer"
            >
              <Film className="w-3.5 h-3.5" />
              Browse Video
            </button>
            <button
              onClick={handleBrowseFolder}
              className="flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-medium bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] transition cursor-pointer"
            >
              <FolderPlus className="w-3.5 h-3.5" />
              Scan Folder
            </button>
          </div>
        </div>
      ) : (
        <div
          className={`rounded-2xl border transition p-4 bg-[var(--bg-surface)] flex flex-wrap items-center justify-between gap-4 ${
            dragActive ? 'border-[var(--accent)] ring-2 ring-[var(--accent)]/30' : 'border-[var(--border-subtle)]'
          }`}
        >
          <div className="flex items-center gap-3.5 min-w-0 flex-1">
            <div className="w-12 h-12 rounded-xl bg-gradient-to-br from-[var(--accent)]/25 to-[#7e22ce]/25 border border-white/10 flex items-center justify-center shrink-0">
              <Film className="w-5 h-5 text-[var(--accent)]" />
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-2 flex-wrap">
                <h2 className="text-sm font-semibold truncate">{media.clean_title || media.filename}</h2>
                {hasTranscript && (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-[var(--success)]/15 text-[var(--success)]">
                    <CheckCircle2 className="w-3 h-3" />
                    Transcript Ready
                  </span>
                )}
              </div>
              <div className="flex items-center gap-2 text-[11px] text-[var(--text-muted)] mt-1 flex-wrap">
                <span>{media.video_res}</span>
                <span>·</span>
                <span>{media.video_codec}</span>
                <span>·</span>
                <span>{media.duration_str}</span>
                <span>·</span>
                <span>{media.size_mb >= 1024 ? `${(media.size_mb / 1024).toFixed(2)} GB` : `${media.size_mb} MB`}</span>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            {media.audio_tracks.length > 0 && (
              <select
                value={selectedTrack}
                onChange={(e) => onSelectTrack(Number(e.target.value))}
                disabled={job.busy}
                className="rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-1.5 text-xs focus:outline-none focus:border-[var(--accent)]"
                title="Select audio track to analyze and clean"
              >
                {media.audio_tracks.map((t) => (
                  <option key={t.audio_index} value={t.audio_index}>
                    Track {t.audio_index}: {t.language || t.lang_code || 'Unknown'} · {t.codec || ''} {t.channels_desc || ''}
                    {t.is_default ? ' (Default)' : ''}
                  </option>
                ))}
              </select>
            )}
            <button
              onClick={handleBrowseFiles}
              disabled={job.busy}
              className="px-3 py-1.5 rounded-lg text-xs font-medium bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] disabled:opacity-40 cursor-pointer"
            >
              Change
            </button>
            <button
              onClick={handleBrowseFolder}
              disabled={job.busy}
              className="px-3 py-1.5 rounded-lg text-xs font-medium bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] disabled:opacity-40 cursor-pointer"
            >
              + Folder
            </button>
          </div>
        </div>
      )}

      {/* Main 2-Column Workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 flex-1 min-h-0">
        {/* Left: Audio Mode + Word Selection */}
        <div className="xl:col-span-7 flex flex-col gap-4">
          {/* Audio Engine Mode */}
          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Audio Censor Engine
              </h3>
              <span className="text-[11px] text-[var(--text-muted)]">
                Effect:{' '}
                <span className="text-white font-medium capitalize">
                  {(settings?.mute_mode || 'silence').replace('_', ' ')}
                </span>
              </span>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              <button
                onClick={() => setAudioMode('htdemucs')}
                disabled={job.busy}
                className={`rounded-xl border p-3 text-left transition cursor-pointer ${
                  audioMode === 'htdemucs'
                    ? 'border-[#a855f7] bg-[#a855f7]/12'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:border-[#3b4252]'
                }`}
              >
                <div className="flex items-center gap-2 text-xs font-semibold">
                  <Sparkles className="w-3.5 h-3.5 text-[#c084fc]" />
                  HTDemucs AI
                </div>
                <p className="text-[10.5px] text-[var(--text-muted)] mt-1 leading-snug">
                  Vocal-only mute; preserves music & FX
                </p>
              </button>

              <button
                onClick={() => setAudioMode('standard')}
                disabled={job.busy}
                className={`rounded-xl border p-3 text-left transition cursor-pointer ${
                  audioMode === 'standard'
                    ? 'border-[var(--accent)] bg-[var(--accent)]/12'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:border-[#3b4252]'
                }`}
              >
                <div className="flex items-center gap-2 text-xs font-semibold">
                  <VolumeX className="w-3.5 h-3.5 text-[var(--accent)]" />
                  Standard FFmpeg
                </div>
                <p className="text-[10.5px] text-[var(--text-muted)] mt-1 leading-snug">
                  Fast full-channel mute/bleep/muffle
                </p>
              </button>

              <button
                onClick={() => setAudioMode('center')}
                disabled={job.busy}
                className={`rounded-xl border p-3 text-left transition cursor-pointer ${
                  audioMode === 'center'
                    ? 'border-[var(--success)] bg-[var(--success)]/12'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:border-[#3b4252]'
                }`}
              >
                <div className="flex items-center gap-2 text-xs font-semibold">
                  <Volume2 className="w-3.5 h-3.5 text-[var(--success)]" />
                  Center-Only (5.1)
                </div>
                <p className="text-[10.5px] text-[var(--text-muted)] mt-1 leading-snug">
                  Mutes FC dialogue channel on surround
                </p>
              </button>
            </div>

            {audioMode === 'htdemucs' && !health?.htdemucs?.available && (
              <p className="text-[11px] text-[var(--warning)] bg-[var(--warning)]/10 border border-[var(--warning)]/25 rounded-lg px-3 py-2">
                HTDemucs runtime is not installed yet — install it in Settings → AI & Runtimes, or runs will fall back to Standard FFmpeg.
              </p>
            )}
          </div>

          {/* Preset & Word Selection */}
          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 flex flex-col gap-3 flex-1">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <div className="flex items-center gap-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  Target Words & Presets
                </h3>
                <span className="px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-[var(--accent)]/15 text-[var(--accent)] tabular-nums">
                  {selectedWords.length} selected{hasTranscript ? ` · ${totalSelectedHits} hits` : ''}
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                <select
                  value={activePreset}
                  onChange={(e) => onSelectPreset(e.target.value)}
                  className="rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-1 text-xs focus:outline-none focus:border-[var(--accent)]"
                >
                  {Object.keys(presets).map((name) => (
                    <option key={name} value={name}>
                      Preset: {name}
                    </option>
                  ))}
                  <option value="Custom">Custom Selection</option>
                </select>
                <button
                  onClick={() => onSetWords(allWords)}
                  className="px-2 py-1 rounded-lg text-[11px] bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] cursor-pointer"
                >
                  All
                </button>
                <button
                  onClick={() => onSetWords([])}
                  className="px-2 py-1 rounded-lg text-[11px] bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] cursor-pointer"
                >
                  Clear
                </button>
                <button
                  onClick={() => setSavingPreset((s) => !s)}
                  className="p-1.5 rounded-lg bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] text-[var(--text-muted)] hover:text-white cursor-pointer"
                  title="Save current word list as preset"
                >
                  <Save className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            {savingPreset && (
              <div className="flex items-center gap-2">
                <input
                  value={newPresetName}
                  onChange={(e) => setNewPresetName(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && confirmSavePreset()}
                  placeholder="Preset name (e.g. Family Night)..."
                  className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5 text-xs focus:outline-none focus:border-[var(--accent)]"
                />
                <button
                  onClick={confirmSavePreset}
                  className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-[var(--accent)] text-white cursor-pointer"
                >
                  Save
                </button>
              </div>
            )}

            <div className="flex flex-wrap gap-1.5 max-h-56 overflow-y-auto pr-1">
              {allWords.map((word) => {
                const active = selectedWords.includes(word)
                const cnt = wordCounts[word] ?? 0
                return (
                  <button
                    key={word}
                    onClick={() => onToggleWord(word)}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium border transition cursor-pointer ${
                      active
                        ? 'bg-[var(--accent)]/20 border-[var(--accent)] text-white'
                        : 'bg-[var(--bg-elevated)]/60 border-[var(--border-subtle)] text-[var(--text-muted)] hover:text-white hover:border-[#3b4252]'
                    }`}
                  >
                    <span>{word}</span>
                    {hasTranscript && (
                      <span
                        className={`text-[10px] px-1 rounded tabular-nums ${
                          cnt > 0
                            ? active
                              ? 'bg-[var(--accent)] text-white'
                              : 'bg-white/10 text-white'
                            : 'opacity-40'
                        }`}
                      >
                        {cnt}
                      </span>
                    )}
                  </button>
                )
              })}
            </div>

            {/* Multi-Version Output Tracks */}
            <div className="pt-2 border-t border-[var(--border-subtle)] flex items-center gap-2 flex-wrap">
              <span className="inline-flex items-center gap-1 text-[11px] text-[var(--text-muted)] mr-1">
                <Layers className="w-3.5 h-3.5" />
                Multi-version tracks:
              </span>
              {Object.keys(presets).map((name) => {
                const on = versionTracks.includes(name)
                return (
                  <button
                    key={name}
                    onClick={() => onToggleVersionTrack(name)}
                    className={`px-2 py-0.5 rounded-md text-[11px] border transition cursor-pointer ${
                      on
                        ? 'border-[#30d158] bg-[#30d158]/15 text-[#30d158] font-medium'
                        : 'border-[var(--border-subtle)] text-[var(--text-muted)] hover:text-white'
                    }`}
                  >
                    {on ? '✓ ' : ''}{name}
                  </button>
                )
              })}
            </div>
          </div>
        </div>

        {/* Right: Pipeline Action + Queue */}
        <div className="xl:col-span-5 flex flex-col gap-4">
          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Pipeline Control
              </h3>
              <span className="text-xs font-medium text-[var(--accent)] tabular-nums">
                {job.busy ? `${job.progress}%` : hasTranscript ? 'Ready to Mute' : 'Idle'}
              </span>
            </div>

            {/* 4-Step Pipeline Pill */}
            <div className="grid grid-cols-4 gap-1.5">
              {STEPS.map((s) => {
                const done = (!job.busy && hasTranscript && s.id <= 2) || job.step > s.id || (!job.busy && Boolean(job.output_file))
                const active = job.busy && job.step === s.id
                return (
                  <div
                    key={s.id}
                    className={`rounded-lg px-2 py-1.5 text-center border text-[10.5px] font-medium transition ${
                      active
                        ? 'border-[var(--accent)] bg-[var(--accent)]/15 text-white'
                        : done
                          ? 'border-[var(--success)]/40 bg-[var(--success)]/10 text-[var(--success)]'
                          : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 text-[var(--text-muted)]'
                    }`}
                  >
                    {s.id}. {s.label}
                  </div>
                )
              })}
            </div>

            {/* Progress Bar */}
            <div className="space-y-1.5">
              <div className="h-2.5 rounded-full bg-[var(--bg-elevated)] overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    job.busy ? 'bg-[var(--accent)]' : job.output_file ? 'bg-[var(--success)]' : 'bg-[var(--accent)]/40'
                  }`}
                  style={{ width: `${job.busy ? Math.max(2, job.progress) : job.progress}%` }}
                />
              </div>
              <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                <span className="truncate">{job.status_text}</span>
                <span className="tabular-nums shrink-0 ml-2">{job.eta_label}</span>
              </div>
            </div>

            {/* Primary Actions */}
            <div className="flex flex-col gap-2">
              {job.busy ? (
                <button
                  onClick={onCancel}
                  className="w-full flex items-center justify-center gap-2 py-2.5 rounded-xl text-xs font-semibold bg-[var(--danger)] text-white hover:brightness-110 transition cursor-pointer"
                >
                  <Square className="w-3.5 h-3.5 fill-current" />
                  Cancel Active Job
                </button>
              ) : (
                <>
                  {!hasTranscript ? (
                    <button
                      disabled={!media}
                      onClick={() => onAnalyze(false)}
                      className="w-full flex items-center justify-center gap-2 py-2.5 rounded-xl text-xs font-semibold bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] disabled:opacity-40 transition cursor-pointer"
                    >
                      <Play className="w-3.5 h-3.5 fill-current" />
                      Analyze Movie (Whisper AI)
                    </button>
                  ) : (
                    <button
                      disabled={!canMute}
                      onClick={onMute}
                      className="w-full flex items-center justify-center gap-2 py-2.5 rounded-xl text-xs font-semibold bg-[var(--success)] text-black hover:brightness-110 disabled:opacity-40 transition cursor-pointer"
                    >
                      <ShieldCheck className="w-4 h-4" />
                      {versionTracks.length > 0
                        ? `Mute Movie (${versionTracks.length} Editions)`
                        : `Mute Movie (${totalSelectedHits} Hits)`}
                    </button>
                  )}

                  <div className="grid grid-cols-2 gap-2">
                    <button
                      disabled={!media}
                      onClick={() => onAnalyze(true)}
                      className="flex items-center justify-center gap-1.5 py-2 rounded-xl text-xs font-medium bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] disabled:opacity-40 cursor-pointer"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                      Re-Analyze
                    </button>
                    <button
                      onClick={onOpenVerify}
                      className="flex items-center justify-center gap-1.5 py-2 rounded-xl text-xs font-medium bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] cursor-pointer"
                    >
                      <AudioWaveform className="w-3.5 h-3.5 text-[var(--accent)]" />
                      Verify Studio
                    </button>
                  </div>
                </>
              )}
            </div>

            {job.output_file && !job.busy && (
              <div className="rounded-xl border border-[var(--success)]/35 bg-[var(--success)]/10 p-3 space-y-2">
                <div className="flex items-center gap-2 text-xs font-semibold text-[var(--success)]">
                  <CheckCircle2 className="w-4 h-4" />
                  Clean file ready!
                </div>
                <div className="text-[11px] text-[#d6d9e0] truncate" title={job.output_file}>
                  {basename(job.output_file)}
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={() => nativeOpenPath(job.output_file)}
                    className="flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-[var(--success)] text-black cursor-pointer"
                  >
                    <Play className="w-3 h-3" /> Play
                  </button>
                  <button
                    onClick={() => nativeReveal(job.output_file)}
                    className="flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-medium bg-black/30 hover:bg-black/50 text-white cursor-pointer"
                  >
                    <FolderOpen className="w-3 h-3" /> Reveal
                  </button>
                </div>
              </div>
            )}

            {job.busy && job.batch_total > 1 && (
              <div className="flex items-center gap-2 text-[11px] text-[var(--text-muted)]">
                <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent)]" />
                Batch file {job.batch_index} of {job.batch_total}
              </div>
            )}
          </div>

          {/* Batch Queue */}
          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 flex-1 flex flex-col gap-2.5 min-h-[140px]">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Batch Queue ({queue.length})
              </h3>
              {queue.length > 0 && (
                <button
                  onClick={onClearQueue}
                  className="text-[11px] text-[var(--text-muted)] hover:text-[var(--danger)] cursor-pointer"
                >
                  Clear
                </button>
              )}
            </div>
            {queue.length === 0 ? (
              <p className="text-xs text-[var(--text-muted)] italic py-4 text-center">
                Drop multiple videos or scan a folder to queue a batch.
              </p>
            ) : (
              <div className="space-y-1.5 overflow-y-auto max-h-48">
                {queue.map((p) => (
                  <div
                    key={p}
                    className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)]/60 text-xs"
                  >
                    <button
                      onClick={() => onLoadMovie(p)}
                      className="truncate text-left flex-1 hover:text-[var(--accent)] cursor-pointer"
                      title={p}
                    >
                      {basename(p)}
                    </button>
                    <button
                      onClick={() => onRemoveQueueItem(p)}
                      className="p-1 text-[var(--text-muted)] hover:text-[var(--danger)] cursor-pointer"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
