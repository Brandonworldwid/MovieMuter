import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Bell,
  CheckCircle2,
  Cpu,
  Download,
  FolderOpen,
  Gauge,
  HardDrive,
  Play,
  RefreshCw,
  Save,
  Sliders,
  Sparkles,
  Square,
  Trash2,
  Volume2,
  Zap,
} from 'lucide-react'
import { PageHeader } from '../components/PageHeader'
import { Toggle } from '../components/Toggle'
import { api, nativePickFiles, nativePickFolder, resolveSeparatorFallbackLabel } from '../lib/api'
import { useCensorPreview } from '../lib/audioPreview'
import type {
  JobState,
  ModelCatalogItem,
  ModelCatalogResponse,
  RuntimeStatus,
  SeparatorEngineInfo,
  SettingsMap,
} from '../lib/types'

interface SettingsPageProps {
  settings: SettingsMap
  presets: Record<string, string[]>
  runtime: RuntimeStatus | null
  job: JobState
  onSave: (updates: Partial<SettingsMap>) => Promise<void>
  onDeletePreset: (name: string) => Promise<void>
  onInstallCuda: () => void
  onInstallDemucs: () => void
  onRefreshRuntime: () => void
  onCancel: () => void
  onCheckUpdates: () => void
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void
}

type SetTab = 'general' | 'audio' | 'ai' | 'automation'

const fmtMb = (mb: number) => (mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${mb.toFixed(0)} MB`)

export function SettingsPage({
  settings,
  presets,
  runtime,
  job,
  onSave,
  onDeletePreset,
  onInstallCuda,
  onInstallDemucs,
  onRefreshRuntime,
  onCancel,
  onCheckUpdates,
  onToast,
}: SettingsPageProps) {
  const [tab, setTab] = useState<SetTab>('general')
  const [draft, setDraft] = useState<SettingsMap>(settings)
  const [filterText, setFilterText] = useState((settings.filter_words || []).join('\n'))
  const [allowText, setAllowText] = useState((settings.allowlist_phrases || []).join('\n'))
  const [saving, setSaving] = useState(false)
  const [catalog, setCatalog] = useState<ModelCatalogResponse | null>(null)
  const [deletingId, setDeletingId] = useState('')
  const prevJobTypeRef = useRef(job.job_type)
  const preview = useCensorPreview((msg) => onToast(msg, 'error'))

  const handlePreviewEffect = (
    key: string,
    effect: string,
    opts?: { bleepStyle?: string; customWav?: string }
  ) => {
    if (effect === 'silence') {
      onToast('Silence mutes flagged words cleanly to 0 dB (silent drop).', 'info')
    } else if (effect === 'custom_wav' && !(opts?.customWav || '').trim()) {
      onToast('Select a custom .WAV file first.', 'info')
      return
    }
    preview.togglePlay(key, {
      effect,
      bleepStyle: opts?.bleepStyle,
      customWav: opts?.customWav,
    })
  }

  const refreshCatalog = useCallback(async () => {
    try {
      const res = await api.get<ModelCatalogResponse>('/api/models/catalog')
      setCatalog(res)
    } catch {
      // ignore
    }
  }, [])

  useEffect(() => {
    if (tab === 'ai') refreshCatalog()
  }, [tab, refreshCatalog])

  useEffect(() => {
    const prevType = prevJobTypeRef.current
    prevJobTypeRef.current = job.job_type
    if (prevType === 'model_download' && !job.busy) {
      refreshCatalog()
    }
  }, [job.busy, job.job_type, refreshCatalog])

  useEffect(() => {
    setDraft(settings)
    setFilterText((settings.filter_words || []).join('\n'))
    setAllowText((settings.allowlist_phrases || []).join('\n'))
  }, [settings])

  const hasUnsaved = useMemo(() => {
    if (filterText !== (settings.filter_words || []).join('\n')) return true
    if (allowText !== (settings.allowlist_phrases || []).join('\n')) return true
    return JSON.stringify(draft) !== JSON.stringify(settings)
  }, [draft, settings, filterText, allowText])

  const setField = <K extends keyof SettingsMap>(key: K, val: SettingsMap[K]) => {
    setDraft((prev) => ({ ...prev, [key]: val }))
  }

  const handleSave = async () => {
    setSaving(true)
    try {
      const updates: Partial<SettingsMap> = {
        ...draft,
        filter_words: filterText
          .split(/\r?\n|,/)
          .map((s) => s.trim())
          .filter(Boolean),
        allowlist_phrases: allowText
          .split(/\r?\n|,/)
          .map((s) => s.trim())
          .filter(Boolean),
      }
      await onSave(updates)
      onToast('Settings saved.', 'success')
    } catch (err: any) {
      onToast(err.message, 'error')
    } finally {
      setSaving(false)
    }
  }

  const testDiscord = async () => {
    try {
      await api.post('/api/settings/test-discord', { webhook_url: draft.discord_webhook })
      onToast('Test Discord notification sent!', 'success')
    } catch (err: any) {
      onToast(err.message, 'error')
    }
  }

  const testServer = async (kind: 'plex' | 'jellyfin') => {
    try {
      await api.post('/api/settings/test-media-server', {
        server_type: kind,
        url: kind === 'plex' ? draft.plex_url : draft.jellyfin_url,
        token: kind === 'plex' ? draft.plex_token : draft.jellyfin_api_key,
      })
      onToast(`${kind === 'plex' ? 'Plex' : 'Jellyfin'} connection succeeded!`, 'success')
    } catch (err: any) {
      onToast(err.message, 'error')
    }
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-[1440px] mx-auto w-full flex flex-col gap-5 p-6">
        <PageHeader
          title="Settings"
          subtitle="Configure presets, audio processing, AI models, and server integrations"
          actions={
            <>
              {hasUnsaved && (
                <span className="px-3 py-1 rounded-full text-xs font-semibold bg-[var(--warning)]/15 text-[var(--warning)] border border-[var(--warning)]/35">
                  Unsaved changes
                </span>
              )}
              <button
                type="button"
                disabled={saving}
                onClick={handleSave}
                className="h-10 px-5 flex items-center gap-2 rounded-xl text-sm font-semibold bg-[var(--success)] text-black hover:brightness-110 disabled:opacity-50 cursor-pointer"
              >
                <Save className="w-4 h-4" />
                {saving ? 'Saving...' : 'Save Settings'}
              </button>
            </>
          }
        />

        {/* Tab Bar */}
        <div className="inline-flex rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-1 gap-1 w-fit flex-wrap">
          {(
            [
              ['general', 'Words & Theme', Sliders],
              ['audio', 'Audio & Tracks', Volume2],
              ['ai', 'AI & Runtimes', Cpu],
              ['automation', 'Servers & Updates', Bell],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              type="button"
              key={id}
              onClick={() => setTab(id)}
              className={`h-9 flex items-center gap-2 px-4 rounded-lg text-xs font-semibold transition cursor-pointer ${
                tab === id
                  ? 'bg-[var(--accent)] text-white shadow-sm'
                  : 'text-[var(--text-muted)] hover:text-white'
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {label}
            </button>
          ))}
        </div>

        {/* GENERAL TAB */}
        {tab === 'general' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-start">
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
              <div>
                <h2 className="text-sm font-semibold">Filter Word List</h2>
                <p className="text-xs text-[var(--text-muted)] mt-0.5">
                  One word or phrase per line (or comma-separated).
                </p>
              </div>
              <textarea
                value={filterText}
                onChange={(e) => setFilterText(e.target.value)}
                rows={10}
                className="w-full rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] p-3.5 text-[13px] font-mono leading-relaxed"
              />
              <div className="space-y-2 pt-3 border-t border-[var(--border-subtle)]">
                <div className="text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider">
                  Custom Presets
                </div>
                <div className="flex flex-wrap gap-2">
                  {Object.keys(presets)
                    .filter((n) => n !== 'Clean' && n !== 'DreamClean')
                    .map((n) => (
                      <span
                        key={n}
                        className="inline-flex items-center gap-2 px-3 py-1.5 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-[13px]"
                      >
                        {n}
                        <button
                          type="button"
                          onClick={() => onDeletePreset(n)}
                          className="text-[var(--text-muted)] hover:text-[var(--danger)] cursor-pointer"
                          title={`Delete ${n}`}
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </span>
                    ))}
                  {Object.keys(presets).length <= 2 && (
                    <span className="text-xs text-[var(--text-muted)] italic">
                      No custom presets saved yet.
                    </span>
                  )}
                </div>
              </div>
            </div>

            <div className="space-y-5">
              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-3">
                <Toggle
                  checked={Boolean(draft.allowlist_enabled)}
                  onChange={(v) => setField('allowlist_enabled', v)}
                  label="Allowlist Phrases"
                  description="Skip harmless phrases like 'God bless' or 'cockpit' across audio & subtitles"
                />
                <textarea
                  value={allowText}
                  onChange={(e) => setAllowText(e.target.value)}
                  rows={6}
                  className="w-full rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] p-3.5 text-[13px] font-mono leading-relaxed"
                />
              </div>

              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 grid grid-cols-1 sm:grid-cols-2 gap-4 text-[13px]">
                <label className="space-y-1.5">
                  <span className="text-xs font-medium text-[var(--text-muted)]">App Theme</span>
                  <select
                    value={draft.theme}
                    onChange={(e) => setField('theme', e.target.value)}
                    className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3"
                  >
                    <option value="dark_gray">Dark Studio</option>
                    <option value="midnight">Midnight Blue</option>
                    <option value="slate">Emerald Slate</option>
                    <option value="purple">Royal Violet</option>
                  </select>
                </label>
                <label className="space-y-1.5">
                  <span className="text-xs font-medium text-[var(--text-muted)]">
                    Session Log Format
                  </span>
                  <select
                    value={draft.log_format}
                    onChange={(e) => setField('log_format', e.target.value)}
                    className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3"
                  >
                    <option value="txt">Plain Text (.txt)</option>
                    <option value="json">Structured JSON (.json)</option>
                  </select>
                </label>
              </div>
            </div>
          </div>
        )}

        {/* AUDIO TAB */}
        {tab === 'audio' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-start">
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
              <h2 className="text-sm font-semibold">Censor Effect & Timing</h2>
              <div className="space-y-2">
                <span className="text-xs text-[var(--text-muted)] block">Mute Effect</span>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {(
                    [
                      ['silence', 'Silence', 'Clean 0 dB drop'],
                      ['reverse', 'Reverse-Vocal Scramble', 'Backwards vocal feel'],
                      ['muffle', '350 Hz Low-Pass Muffle', 'Soft muffled drop'],
                      ['bleep', '1 kHz Bleep', 'Classic broadcast tone'],
                      ['soft_chime', 'Soft Chime', '528 + 792 Hz chord'],
                      ['custom_wav', 'Custom .WAV', 'Your own sound clip'],
                    ] as const
                  ).map(([val, label, hint]) => {
                    const selected = draft.mute_mode === val
                    const pKey = `effect:${val}`
                    const isPlaying = preview.playingKey === pKey
                    return (
                      <div
                        key={val}
                        className={`flex items-center justify-between gap-2 rounded-xl border px-3 py-2.5 text-left transition ${
                          selected
                            ? 'border-[var(--accent)] bg-[var(--accent)]/12'
                            : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:bg-[var(--bg-hover)]'
                        }`}
                      >
                        <button
                          type="button"
                          aria-pressed={selected}
                          onClick={() => setField('mute_mode', val)}
                          className="min-w-0 flex-1 text-left cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] rounded-lg"
                        >
                          <div className="text-[12.5px] font-semibold truncate">{label}</div>
                          <div className="text-[10.5px] text-[var(--text-muted)] truncate">{hint}</div>
                        </button>
                        <button
                          type="button"
                          title={isPlaying ? `Stop ${label} preview` : `Play ${label} preview`}
                          aria-label={isPlaying ? `Stop ${label} preview` : `Play ${label} preview`}
                          onClick={() => {
                            handlePreviewEffect(pKey, val, {
                              bleepStyle: val === 'bleep' ? '1000hz' : draft.bleep_style,
                              customWav: val === 'custom_wav' ? draft.custom_bleep_wav : undefined,
                            })
                          }}
                          className={`h-8 w-8 rounded-lg inline-flex items-center justify-center shrink-0 transition cursor-pointer ${
                            isPlaying
                              ? 'bg-[var(--danger)] text-white'
                              : 'bg-black/25 hover:bg-[var(--accent)] text-[var(--text-secondary)] hover:text-white'
                          }`}
                        >
                          {isPlaying ? (
                            <Square className="w-3.5 h-3.5 fill-current" />
                          ) : (
                            <Play className="w-3.5 h-3.5 fill-current" />
                          )}
                        </button>
                      </div>
                    )
                  })}
                </div>
              </div>
              <div className="grid grid-cols-2 gap-3.5 text-[13px]">
                <div className="space-y-1.5 col-span-2">
                  <span className="text-xs text-[var(--text-muted)]">Bleep Style</span>
                  <div className="flex gap-2">
                    <select
                      value={draft.bleep_style}
                      onChange={(e) => setField('bleep_style', e.target.value)}
                      className="flex-1 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3"
                    >
                      <option value="1000hz">1000 Hz Classic</option>
                      <option value="soft_chime">Soft Chime</option>
                    </select>
                    <button
                      type="button"
                      title={
                        preview.playingKey === 'bleep_style'
                          ? 'Stop bleep preview'
                          : 'Play bleep preview'
                      }
                      aria-label={
                        preview.playingKey === 'bleep_style'
                          ? 'Stop bleep preview'
                          : 'Play bleep preview'
                      }
                      onClick={() =>
                        handlePreviewEffect('bleep_style', 'bleep', {
                          bleepStyle: draft.bleep_style || '1000hz',
                        })
                      }
                      className={`h-10 w-10 rounded-xl inline-flex items-center justify-center border shrink-0 transition cursor-pointer ${
                        preview.playingKey === 'bleep_style'
                          ? 'bg-[var(--danger)] border-[var(--danger)] text-white'
                          : 'bg-[var(--bg-elevated)] border-[var(--border-subtle)] hover:bg-[var(--accent)] hover:border-[var(--accent)] hover:text-white'
                      }`}
                    >
                      {preview.playingKey === 'bleep_style' ? (
                        <Square className="w-3.5 h-3.5 fill-current" />
                      ) : (
                        <Play className="w-3.5 h-3.5 fill-current" />
                      )}
                    </button>
                  </div>
                </div>
                <label className="space-y-1.5">
                  <span className="text-xs text-[var(--text-muted)]">Start Padding (s)</span>
                  <input
                    type="number"
                    step={0.02}
                    value={draft.start_padding}
                    onChange={(e) => setField('start_padding', Number(e.target.value))}
                    className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 tabular-nums"
                  />
                </label>
                <label className="space-y-1.5">
                  <span className="text-xs text-[var(--text-muted)]">End Padding (s)</span>
                  <input
                    type="number"
                    step={0.02}
                    value={draft.end_padding}
                    onChange={(e) => setField('end_padding', Number(e.target.value))}
                    className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 tabular-nums"
                  />
                </label>
                <label className="space-y-1.5">
                  <span className="text-xs text-[var(--text-muted)]">Fade Duration (s)</span>
                  <input
                    type="number"
                    step={0.02}
                    value={draft.fade_duration}
                    onChange={(e) => setField('fade_duration', Number(e.target.value))}
                    className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 tabular-nums"
                  />
                </label>
              </div>
              <div className="space-y-1.5">
                <span className="text-xs text-[var(--text-muted)]">Custom Censor Sound (.WAV)</span>
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={draft.custom_bleep_wav}
                    onChange={(e) => setField('custom_bleep_wav', e.target.value)}
                    placeholder="Path to custom .wav file..."
                    className="flex-1 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm"
                  />
                  <button
                    type="button"
                    title={
                      preview.playingKey === 'custom_wav_input'
                        ? 'Stop custom audio preview'
                        : 'Play custom audio preview'
                    }
                    aria-label={
                      preview.playingKey === 'custom_wav_input'
                        ? 'Stop custom audio preview'
                        : 'Play custom audio preview'
                    }
                    onClick={() =>
                      handlePreviewEffect('custom_wav_input', 'custom_wav', {
                        customWav: draft.custom_bleep_wav,
                      })
                    }
                    className={`h-10 w-10 rounded-xl inline-flex items-center justify-center border shrink-0 transition cursor-pointer ${
                      preview.playingKey === 'custom_wav_input'
                        ? 'bg-[var(--danger)] border-[var(--danger)] text-white'
                        : 'bg-[var(--bg-elevated)] border-[var(--border-subtle)] hover:bg-[var(--accent)] hover:border-[var(--accent)] hover:text-white'
                    }`}
                  >
                    {preview.playingKey === 'custom_wav_input' ? (
                      <Square className="w-3.5 h-3.5 fill-current" />
                    ) : (
                      <Play className="w-3.5 h-3.5 fill-current" />
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      const f = await nativePickFiles(
                        'Select Custom .WAV',
                        ['WAV Audio (*.wav)'],
                        false
                      )
                      if (f[0]) setField('custom_bleep_wav', f[0])
                    }}
                    className="h-10 px-4 rounded-xl text-sm font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] cursor-pointer"
                  >
                    Browse
                  </button>
                </div>
              </div>

              <div className="pt-4 border-t border-[var(--border-subtle)] space-y-3">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <span className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    Surgical Phoneme Dip (CTC Alignment)
                  </span>
                  {runtime?.phoneme_aligner?.available ? (
                    <span className="px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-[var(--success)]/15 text-[var(--success)]">
                      Ready · {runtime.phoneme_aligner.has_cuda ? 'CUDA' : 'CPU'}
                    </span>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setTab('ai')}
                      className="px-2.5 py-0.5 rounded-full text-[10.5px] font-semibold bg-[var(--warning)]/15 text-[var(--warning)] hover:bg-[var(--warning)]/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] transition-colors cursor-pointer"
                    >
                      {runtime?.phoneme_aligner?.runtime_ready
                        ? 'Download MMS-300M in AI & Runtimes'
                        : 'Install AI Runtime in AI & Runtimes'}
                    </button>
                  )}
                </div>

                <Toggle
                  checked={Boolean(draft.surgical_phoneme_dip)}
                  onChange={(v) => setField('surgical_phoneme_dip', v)}
                  label="Enable 20 ms CTC phoneme snapping"
                  description="Snaps Whisper and subtitle mute windows to exact spoken millisecond boundaries using MMS-300M"
                />

                <div
                  role="radiogroup"
                  aria-label="Phoneme dip style"
                  className="grid grid-cols-1 sm:grid-cols-2 gap-2"
                >
                  {(
                    [
                      [
                        'phoneme_core',
                        'Phoneme Dip (Smoothest)',
                        'Dips only the profane vowel core (f[uck], mother[fuck]er); full-word snaps sacred & 3-letter words.',
                      ],
                      [
                        'tight_word',
                        'Exact Word Snap (Strictest)',
                        'Silences 100% of the spoken word at exact 20 ms boundaries (+25 ms / +35 ms) with neighbor protection.',
                      ],
                    ] as const
                  ).map(([val, label, hint]) => {
                    const active = (draft.phoneme_dip_style || 'phoneme_core') === val
                    const other = val === 'phoneme_core' ? 'tight_word' : 'phoneme_core'
                    return (
                      <button
                        key={val}
                        type="button"
                        role="radio"
                        aria-checked={active}
                        onClick={() => setField('phoneme_dip_style', val)}
                        onKeyDown={(e) => {
                          if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
                            e.preventDefault()
                            setField('phoneme_dip_style', other)
                          }
                        }}
                        className={`rounded-xl border px-3 py-2.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] cursor-pointer ${
                          active
                            ? 'border-[var(--accent)] bg-[var(--accent)]/12'
                            : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:bg-[var(--bg-hover)]'
                        }`}
                      >
                        <div className="text-[12.5px] font-semibold">{label}</div>
                        <div className="text-[11px] text-[var(--text-muted)] mt-0.5 leading-snug">
                          {hint}
                        </div>
                      </button>
                    )
                  })}
                </div>
              </div>
            </div>

            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-2">
              <h2 className="text-sm font-semibold pb-1">Output Tracks, Subtitles & Backups</h2>
              <div className="divide-y divide-[var(--border-subtle)]/60">
                {(
                  [
                    [
                      'auto_censor_subtitles',
                      'Auto-censor embedded/sidecar subtitles',
                      'Rewrites matching text subtitle tracks alongside audio',
                    ],
                    [
                      'hybrid_subtitle_crosscheck',
                      'Hybrid subtitle cross-check',
                      'Uses subtitles to catch profanity Whisper might miss',
                    ],
                    [
                      'export_edl_report',
                      'Export .EDL & _CleanReport.md',
                      'Saves word summary report beside each cleaned movie',
                    ],
                    [
                      'enable_verification',
                      'Clip-only Step 4 verification',
                      'Quickly double-checks muted windows for leaked words',
                    ],
                    [
                      'keep_other_audio_tracks',
                      'Keep other audio tracks',
                      'Stream-copies non-selected languages bit-exact',
                    ],
                    [
                      'keep_original_selected_track',
                      'Multi-version: keep original selected track',
                      'Includes the unmuted track when rendering multiple editions',
                    ],
                    [
                      'keep_subtitles',
                      'Keep subtitle tracks in output',
                      'Preserves existing subtitles inside the remuxed container',
                    ],
                    [
                      'audio_backup_enabled',
                      'Back up original audio before muting',
                      'Saves a stream-copy backup into the folder below',
                    ],
                    [
                      'use_nvenc',
                      'Prefer NVENC hardware encoding',
                      'Uses NVIDIA GPU encoder whenever FFmpeg re-encodes video',
                    ],
                  ] as const
                ).map(([key, label, desc]) => (
                  <div key={key} className="py-1">
                    <Toggle
                      checked={Boolean(draft[key])}
                      onChange={(v) => setField(key, v)}
                      label={label}
                      description={desc}
                    />
                  </div>
                ))}
              </div>
              <div className="flex gap-2 pt-3">
                <input
                  type="text"
                  value={draft.audio_backup_dir}
                  onChange={(e) => setField('audio_backup_dir', e.target.value)}
                  placeholder="Backup folder (blank = AppData default)"
                  className="flex-1 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm"
                />
                <button
                  type="button"
                  onClick={async () => {
                    const d = await nativePickFolder()
                    if (d) setField('audio_backup_dir', d)
                  }}
                  className="h-10 w-10 inline-flex items-center justify-center rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] cursor-pointer"
                >
                  <FolderOpen className="w-4 h-4" />
                </button>
              </div>
            </div>
          </div>
        )}

        {/* AI & RUNTIMES TAB */}
        {tab === 'ai' && (() => {
          const fallbackEngines: SeparatorEngineInfo[] = [
            {
              id: 'bandit_dnr',
              name: 'Cinema DnR — Bandit-64',
              short_name: 'Cinema DnR (Bandit-64)',
              category: 'cinema_dnr',
              model_id: 'bandit_dnr',
              benchmark: '64-band DnR (Speech/FX/Music) · 142 MB',
              recommended_for: 'Best overall Movies & TV Shows',
              description: '3-stem film/TV separator splitting Dialogue, Music, and SFX.',
              pros: ['Protects explosions & gunfire; distinguishes sung lyrics from spoken swears'],
              cons: ['Heavier than HTDemucs on full-movie extraction'],
            },
            {
              id: 'dbs_tiger_dnr',
              name: 'Cinema DnR — DBS-TIGER',
              short_name: 'Cinema DnR (DBS-TIGER)',
              category: 'cinema_dnr',
              model_id: 'dbs_tiger_dnr',
              benchmark: '15.90 dB Speech SI-SDR · 3.9 MB',
              recommended_for: 'Fastest Cinema Filtering / Express Mode / CPU',
              description: 'Ultra-light 1.0M-param Dynamic Band Splitting 3-stem cinema model.',
              pros: ['Tiny 3.9 MB model with 15.90 dB dialogue isolation; fast on CPU/laptops'],
              cons: ['Slightly lower music/SFX fidelity than Bandit-64 on dense scores'],
            },
            {
              id: 'bs_roformer',
              name: 'BS-RoFormer Vocals (viperx)',
              short_name: 'BS-RoFormer',
              category: 'music_vocal',
              model_id: 'bs_roformer',
              benchmark: '12.97 dB Vocal SDR · 610 MB',
              recommended_for: 'Music/Song Muting, Musicals & Hardest Bleed',
              description: 'Top-tier band-split RoPE transformer for pure vocal isolation.',
              pros: ['Highest raw vocal isolation (+3.8 dB SDR over HTDemucs)'],
              cons: ['610 MB download; treats sung lyrics the same as spoken dialogue'],
            },
            {
              id: 'mel_band_roformer',
              name: 'Mel-Band RoFormer Vocals (viperx)',
              short_name: 'Mel-Band RoFormer',
              category: 'music_vocal',
              model_id: 'mel_band_roformer',
              benchmark: '11.43 dB Vocal SDR · 961 MB',
              recommended_for: 'Smooth Backing Music & Soundtrack Preservation',
              description: 'Perceptual mel-band transformer with smooth instrumental bed.',
              pros: ['Lowest-artifact music bed after removing vocals'],
              cons: ['Largest download (961 MB); treats sung lyrics as dialogue'],
            },
            {
              id: 'htdemucs',
              name: 'HTDemucs (4-Stem)',
              short_name: 'HTDemucs AI',
              category: 'htdemucs',
              model_id: 'htdemucs',
              benchmark: '~9.0 dB Vocal SDR · 84 MB',
              recommended_for: 'Fast All-Rounder & Default Built-In Engine',
              description: 'Fast 4-stem music separator (vocals/drums/bass/other).',
              pros: ['Small 84 MB model and ~73x real-time on RTX 3060'],
              cons: ['Trained on music rather than film SFX'],
            },
          ]
          const sepEngines =
            runtime?.separator_engines && runtime.separator_engines.length > 0
              ? runtime.separator_engines
              : fallbackEngines
          const activeSepId = (draft.vocal_separator_engine || 'htdemucs').toLowerCase()
          const selectedEng = sepEngines.find((e) => e.id === activeSepId) || sepEngines[sepEngines.length - 1]
          const engAvailMap = runtime?.htdemucs?.engines || {}
          const selectedEngCached = Boolean(engAvailMap[selectedEng.id]?.available)

          return (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            <div className="lg:col-span-6 space-y-5">
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
              <h2 className="text-sm font-semibold">Whisper Transcription Settings</h2>
              <div className="grid grid-cols-2 gap-3.5 text-[13px]">
                <label className="space-y-1.5">
                  <span className="text-xs text-[var(--text-muted)]">Model</span>
                  <select
                    value={draft.whisper_model}
                    onChange={(e) => setField('whisper_model', e.target.value)}
                    className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3"
                  >
                    <option value="large-v3">large-v3 (Highest accuracy)</option>
                    <option value="large-v3-turbo">large-v3-turbo (Fastest)</option>
                    <option value="distil-large-v3">distil-large-v3 (Fast English)</option>
                    <option value="medium.en">medium.en</option>
                    <option value="small.en">small.en</option>
                    <option value="base.en">base.en</option>
                  </select>
                </label>
                <label className="space-y-1.5">
                  <span className="text-xs text-[var(--text-muted)]">Speech Capture</span>
                  <select
                    value={draft.speech_capture_mode}
                    onChange={(e) => setField('speech_capture_mode', e.target.value)}
                    className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3"
                  >
                    <option value="balanced">Balanced (VAD 0.35)</option>
                    <option value="sensitive">Sensitive (VAD 0.20)</option>
                    <option value="max_capture">Max Capture (VAD 0.08)</option>
                  </select>
                </label>
                <label className="space-y-1.5">
                  <span className="text-xs text-[var(--text-muted)]">Language</span>
                  <input
                    type="text"
                    value={draft.language}
                    onChange={(e) => setField('language', e.target.value)}
                    className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3"
                  />
                </label>
                <label className="space-y-1.5">
                  <span className="text-xs text-[var(--text-muted)]">Fuzzy Threshold</span>
                  <input
                    type="number"
                    step={0.02}
                    min={0.6}
                    max={1}
                    value={draft.fuzzy_threshold}
                    onChange={(e) => setField('fuzzy_threshold', Number(e.target.value))}
                    className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 tabular-nums"
                  />
                </label>
              </div>
              <Toggle
                checked={Boolean(draft.fuzzy_matching)}
                onChange={(v) => setField('fuzzy_matching', v)}
                label="Enable fuzzy word matching"
                description="Catches misheard spellings like 'fck' or 'sheit' while blocking false positives"
              />
              <Toggle
                checked={Boolean(draft.subtitle_express_mode)}
                onChange={(v) => setField('subtitle_express_mode', v)}
                label="Subtitle-Guided Express Mode (~30s)"
                description="Scan synced text subtitles first and run Whisper + HTDemucs only around flagged lines (auto-falls back to full Whisper if missing or out of sync)"
              />
              <Toggle
                checked={Boolean(draft.turbo_sniper_mode)}
                onChange={(v) => setField('turbo_sniper_mode', v)}
                label="Two-Stage Turbo + large-v3 Sniper (~2 min)"
                description="Runs full-movie large-v3-turbo (~90s) then refines candidate hits, low-confidence segments, and subtitle gaps with large-v3"
              />
              <label className="space-y-1.5 block">
                <span className="text-xs text-[var(--text-muted)]">Initial Prompt</span>
                <input
                  type="text"
                  value={draft.initial_prompt}
                  onChange={(e) => setField('initial_prompt', e.target.value)}
                  className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm"
                />
              </label>
              <div className="space-y-2.5 pt-2 border-t border-[var(--border-subtle)]">
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={draft.model_cache_dir}
                    onChange={(e) => setField('model_cache_dir', e.target.value)}
                    placeholder="Whisper model cache dir (optional)..."
                    className="flex-1 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm"
                  />
                  <button
                    type="button"
                    onClick={async () => {
                      const d = await nativePickFolder()
                      if (d) setField('model_cache_dir', d)
                    }}
                    className="h-10 w-10 inline-flex items-center justify-center rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] cursor-pointer"
                  >
                    <FolderOpen className="w-4 h-4" />
                  </button>
                </div>
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={draft.htdemucs_cache_dir}
                    onChange={(e) => setField('htdemucs_cache_dir', e.target.value)}
                    placeholder="HTDemucs cache dir (optional)..."
                    className="flex-1 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm"
                  />
                  <button
                    type="button"
                    onClick={async () => {
                      const d = await nativePickFolder()
                      if (d) setField('htdemucs_cache_dir', d)
                    }}
                    className="h-10 w-10 inline-flex items-center justify-center rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] cursor-pointer"
                  >
                    <FolderOpen className="w-4 h-4" />
                  </button>
                </div>
              </div>
            </div>

            {/* Vocal / Dialogue Separation Engine Selector */}
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
              <div>
                <h2 className="text-sm font-semibold flex items-center gap-2">
                  <Sparkles className="w-4 h-4 text-[#c084fc]" />
                  Vocal / Dialogue Separation Engine
                </h2>
                <p className="text-xs text-[var(--text-muted)] mt-0.5">
                  Pick Cinema DnR for movies/TV or RoFormer for music & hardest vocal bleed
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                {sepEngines.map((eng) => {
                  const active = activeSepId === eng.id
                  const cached = Boolean(engAvailMap[eng.id]?.available)
                  return (
                    <button
                      key={eng.id}
                      type="button"
                      onClick={() => setField('vocal_separator_engine', eng.id)}
                      className={`text-left rounded-xl border p-3 transition cursor-pointer ${
                        active
                          ? 'border-[#a855f7] bg-[#a855f7]/12'
                          : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:bg-[var(--bg-hover)]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold truncate">{eng.short_name}</span>
                        <span
                          className={`px-1.5 py-0.5 rounded-full text-[9.5px] font-semibold shrink-0 ${
                            cached
                              ? 'bg-[var(--success)]/15 text-[var(--success)]'
                              : 'bg-white/10 text-[var(--text-muted)]'
                          }`}
                        >
                          {cached ? 'Cached' : eng.id === 'htdemucs' ? 'Built-in' : 'Download'}
                        </span>
                      </div>
                      <div className="text-[10.5px] text-[#d8b4fe] mt-1 truncate">
                        {eng.recommended_for}
                      </div>
                    </button>
                  )
                })}
              </div>

              <div className="rounded-xl bg-[var(--bg-elevated)]/65 border border-[var(--border-subtle)] p-3.5 space-y-2 text-xs">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <span className="font-semibold text-[var(--text-primary)]">{selectedEng.name}</span>
                  <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-[var(--accent)]/15 text-[var(--accent)]">
                    {selectedEng.benchmark}
                  </span>
                </div>
                <p className="text-[11.5px] text-[var(--text-muted)]">{selectedEng.description}</p>
                <div className="space-y-1 pt-1">
                  {selectedEng.pros.map((p) => (
                    <div key={p} className="text-[11px] text-[var(--success)] leading-snug">
                      + {p}
                    </div>
                  ))}
                  {selectedEng.cons.map((c) => (
                    <div key={c} className="text-[11px] text-[var(--warning)] leading-snug">
                      - {c}
                    </div>
                  ))}
                </div>
                {!selectedEngCached && selectedEng.id !== 'htdemucs' && (
                  <div className="pt-2 flex items-center justify-between gap-2 flex-wrap border-t border-[var(--border-subtle)]">
                    <span className="text-[11px] text-[var(--text-muted)]">
                      Not cached yet — falls back to{' '}
                      {resolveSeparatorFallbackLabel(
                        selectedEng.id,
                        activeSepId,
                        engAvailMap
                      )}{' '}
                      until downloaded.
                    </span>
                    <button
                      type="button"
                      disabled={job.busy}
                      onClick={() =>
                        api
                          .post('/api/models/download', { model_id: selectedEng.model_id })
                          .catch((e) => onToast(e.message, 'error'))
                      }
                      className="h-7 px-3 inline-flex items-center gap-1 rounded-lg bg-[var(--accent)] text-white text-[11px] font-semibold disabled:opacity-40 cursor-pointer"
                    >
                      <Download className="w-3 h-3" /> Download
                    </button>
                  </div>
                )}
              </div>
            </div>
            </div>

            <div className="lg:col-span-6 space-y-5">
              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-3.5">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold">GPU & Vocal AI Runtimes</h2>
                  <button
                    type="button"
                    onClick={onRefreshRuntime}
                    className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--accent)] hover:underline cursor-pointer"
                  >
                    <RefreshCw className="w-3.5 h-3.5" /> Refresh
                  </button>
                </div>

                <div className="flex items-center justify-between gap-3 rounded-xl bg-[var(--bg-elevated)]/65 border border-[var(--border-subtle)] p-4">
                  <div>
                    <div className="text-sm font-semibold">NVIDIA CUDA 12 / cuDNN 9</div>
                    <div className="text-xs text-[var(--text-muted)] mt-0.5">
                      Official PyPI wheels with SHA-256 verification
                    </div>
                  </div>
                  {runtime?.cuda_installed ? (
                    <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-[var(--success)]/15 text-[var(--success)]">
                      <CheckCircle2 className="w-3.5 h-3.5" /> Installed
                    </span>
                  ) : (
                    <button
                      type="button"
                      disabled={job.busy}
                      onClick={onInstallCuda}
                      className="h-9 px-4 inline-flex items-center gap-1.5 rounded-xl bg-[var(--accent)] text-white text-xs font-semibold disabled:opacity-40 cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5" /> Install
                    </button>
                  )}
                </div>

                <div className="flex items-center justify-between gap-3 rounded-xl bg-[var(--bg-elevated)]/65 border border-[var(--border-subtle)] p-4">
                  <div>
                    <div className="text-sm font-semibold">HTDemucs AI Engine</div>
                    <div className="text-xs text-[var(--text-muted)] mt-0.5">
                      {runtime?.htdemucs?.available
                        ? `Ready${runtime.htdemucs.gpu_name ? ` (${runtime.htdemucs.gpu_name})` : ''}`
                        : 'PyTorch + demucs 4.1.0 isolated runtime'}
                    </div>
                  </div>
                  {runtime?.htdemucs?.available ? (
                    <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-[#a855f7]/20 text-[#d8b4fe]">
                      <CheckCircle2 className="w-3.5 h-3.5" /> Ready
                    </span>
                  ) : (
                    <button
                      type="button"
                      disabled={job.busy}
                      onClick={onInstallDemucs}
                      className="h-9 px-4 inline-flex items-center gap-1.5 rounded-xl bg-[#7e22ce] text-white text-xs font-semibold disabled:opacity-40 cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5" /> Install
                    </button>
                  )}
                </div>
              </div>

              {/* 15s Auto-Tune Hardware Benchmark */}
              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-3.5">
                <div className="flex items-center justify-between gap-3 flex-wrap">
                  <div>
                    <h2 className="text-sm font-semibold flex items-center gap-2">
                      <Gauge className="w-4 h-4 text-[var(--accent)]" />
                      15s Auto-Tune Hardware Benchmark
                    </h2>
                    <p className="text-xs text-[var(--text-muted)] mt-0.5">
                      Measures GPU/CPU speed and recommends optimal Whisper & audio settings
                    </p>
                  </div>
                  {job.busy && job.job_type === 'benchmark' ? (
                    <button
                      type="button"
                      onClick={onCancel}
                      className="h-9 px-3.5 inline-flex items-center gap-1.5 rounded-xl bg-[var(--danger)] text-white text-xs font-semibold cursor-pointer"
                    >
                      <Square className="w-3.5 h-3.5 fill-current" /> Cancel
                    </button>
                  ) : (
                    <button
                      type="button"
                      disabled={job.busy}
                      onClick={() =>
                        api
                          .post('/api/runtime/benchmark')
                          .catch((e) => onToast(e.message, 'error'))
                      }
                      className="h-9 px-4 inline-flex items-center gap-1.5 rounded-xl bg-[var(--accent)] text-white text-xs font-semibold hover:bg-[var(--accent-hover)] disabled:opacity-40 cursor-pointer"
                    >
                      <Gauge className="w-3.5 h-3.5" /> Run Benchmark
                    </button>
                  )}
                </div>

                {job.busy && job.job_type === 'benchmark' && (
                  <div className="space-y-1.5">
                    <div className="h-2 rounded-full bg-[var(--bg-elevated)] overflow-hidden">
                      <div
                        className="h-full bg-[var(--accent)] transition-[width] duration-300"
                        style={{ width: `${Math.max(5, job.progress)}%` }}
                      />
                    </div>
                    <div className="text-xs text-[var(--text-muted)]">{job.status_text}</div>
                  </div>
                )}

                {job.benchmark_result && (
                  <div className="rounded-xl bg-[var(--bg-elevated)]/65 border border-[var(--border-subtle)] p-4 space-y-3 text-xs">
                    <div className="flex items-center justify-between gap-2 flex-wrap">
                      <span className="font-semibold text-[var(--text-primary)]">
                        {job.benchmark_result.hardware.gpu_name
                          ? `${job.benchmark_result.hardware.gpu_name} (${job.benchmark_result.hardware.vram_total_gb} GB VRAM)`
                          : `${job.benchmark_result.hardware.cpu_name} (${job.benchmark_result.hardware.cpu_cores} threads)`}
                      </span>
                      <span className="px-2.5 py-0.5 rounded-full font-semibold uppercase tracking-wide text-[10.5px] bg-[var(--accent)]/15 text-[var(--accent)]">
                        {job.benchmark_result.tier}
                      </span>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11.5px]">
                      <div className="rounded-lg bg-black/25 px-2.5 py-2">
                        <div className="text-[var(--text-muted)]">Compute</div>
                        <div className="font-semibold tabular-nums mt-0.5">
                          {job.benchmark_result.compute_type} · x{job.benchmark_result.batch_size}
                        </div>
                      </div>
                      <div className="rounded-lg bg-black/25 px-2.5 py-2">
                        <div className="text-[var(--text-muted)]">Whisper Speed</div>
                        <div className="font-semibold tabular-nums mt-0.5">
                          {job.benchmark_result.whisper_realtime_x > 0
                            ? `${job.benchmark_result.whisper_realtime_x}× RT`
                            : 'N/A'}
                        </div>
                      </div>
                      <div className="rounded-lg bg-black/25 px-2.5 py-2">
                        <div className="text-[var(--text-muted)]">Est. 2h Movie</div>
                        <div className="font-semibold tabular-nums mt-0.5">
                          {job.benchmark_result.est_2hr_movie_min > 0
                            ? `~${job.benchmark_result.est_2hr_movie_min} min`
                            : 'N/A'}
                        </div>
                      </div>
                      <div className="rounded-lg bg-black/25 px-2.5 py-2">
                        <div className="text-[var(--text-muted)]">RAM</div>
                        <div className="font-semibold tabular-nums mt-0.5">
                          {job.benchmark_result.hardware.ram_total_gb} GB
                        </div>
                      </div>
                    </div>

                    <p className="text-[var(--text-secondary)] leading-relaxed">
                      {job.benchmark_result.summary}
                    </p>
                    {job.benchmark_result.note && (
                      <p className="text-[var(--text-muted)] italic">{job.benchmark_result.note}</p>
                    )}

                    <button
                      type="button"
                      disabled={job.busy}
                      onClick={async () => {
                        const rec = job.benchmark_result?.recommended || {}
                        setDraft((prev) => ({ ...prev, ...rec }))
                        await onSave(rec)
                        onToast('Applied recommended hardware settings.', 'success')
                      }}
                      className="h-9 px-4 inline-flex items-center gap-1.5 rounded-xl bg-[var(--success)] text-black font-semibold hover:brightness-110 disabled:opacity-40 cursor-pointer"
                    >
                      <CheckCircle2 className="w-3.5 h-3.5" /> Apply Recommended Settings
                    </button>
                  </div>
                )}
              </div>

              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-3">
                <div className="flex items-center justify-between gap-3 flex-wrap">
                  <div>
                    <h2 className="text-sm font-semibold">Chatterbox Dubbing Runtime</h2>
                    <p className="text-xs text-[var(--text-muted)] mt-0.5">
                      Isolated dubbing_venv for 23-language zero-shot voice cloning
                    </p>
                  </div>
                  <span
                    className={`px-2.5 py-0.5 rounded-full text-[10.5px] font-semibold ${
                      runtime?.dubbing?.available
                        ? 'bg-[var(--success)]/15 text-[var(--success)]'
                        : 'bg-[var(--warning)]/15 text-[var(--warning)]'
                    }`}
                  >
                    {runtime?.dubbing?.available
                      ? `Ready · ${runtime.dubbing.has_cuda ? 'CUDA' : 'CPU'}`
                      : 'Not installed'}
                  </span>
                </div>
                {!runtime?.dubbing?.available && (
                  <button
                    type="button"
                    disabled={job.busy}
                    onClick={() =>
                      api
                        .post('/api/dubbing/install')
                        .catch((e: unknown) =>
                          onToast(e instanceof Error ? e.message : 'Install failed', 'error')
                        )
                    }
                    className="h-9 px-4 inline-flex items-center gap-1.5 rounded-xl bg-[var(--accent)] text-white text-xs font-semibold hover:bg-[var(--accent-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] disabled:opacity-40 transition-colors cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" /> Install dubbing_venv
                  </button>
                )}
              </div>

              {/* Interactive Model & Cache Manager */}
              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-3.5">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <div className="flex items-center gap-2 flex-wrap">
                    <h2 className="text-sm font-semibold flex items-center gap-2">
                      <HardDrive className="w-4 h-4 text-[var(--accent)]" />
                      Model & Cache Manager
                    </h2>
                    {catalog && (
                      <span className="text-xs text-[var(--text-muted)] tabular-nums">
                        {fmtMb(catalog.total_cached_mb)} cached
                      </span>
                    )}
                    {catalog?.hf_xet_available && (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-[var(--success)]/15 text-[var(--success)]">
                        <Zap className="w-3 h-3" /> hf_xet
                      </span>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      refreshCatalog()
                      onRefreshRuntime()
                    }}
                    className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--accent)] hover:underline cursor-pointer"
                  >
                    <RefreshCw className="w-3.5 h-3.5" /> Refresh
                  </button>
                </div>

                {!catalog ? (
                  <p className="text-xs text-[var(--text-muted)] italic py-3">
                    Scanning local model caches...
                  </p>
                ) : (
                  <div className="space-y-3 max-h-[540px] overflow-y-auto pr-1">
                    {(['cinema_dnr', 'music_vocal', 'aligner', 'translator', 'whisper', 'extra'] as const).map((group) => {
                      const items: ModelCatalogItem[] =
                        group === 'extra'
                          ? catalog.extra_models
                          : group === 'music_vocal'
                            ? catalog.models.filter((m) => m.kind === 'music_vocal' || m.kind === 'htdemucs')
                            : catalog.models.filter((m) => m.kind === group)
                      if (items.length === 0) return null
                      const heading =
                        group === 'cinema_dnr'
                          ? 'Cinema DnR Models (Film & TV — Dialogue / Music / SFX)'
                          : group === 'music_vocal'
                            ? 'Music & Vocal Models'
                            : group === 'aligner'
                              ? 'Phoneme Alignment Models (CTC Forced Alignment)'
                              : group === 'translator'
                                ? 'Offline Translation Models (NLLB-200)'
                                : group === 'whisper'
                                  ? 'Whisper Speech Models'
                                  : 'Other Cached Models'
                      return (
                        <div key={group} className="space-y-2">
                          <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                            {heading}
                          </div>
                          {items.map((m) => {
                            const isDl =
                              job.busy &&
                              job.job_type === 'model_download' &&
                              (job.model_download?.model_id === m.id || job.current_movie === m.id)
                            const dl = isDl ? job.model_download : null
                            const isActiveWhisper = m.kind === 'whisper' && draft.whisper_model === m.id
                            const isActiveSep =
                              Boolean(m.engine_id) &&
                              m.id !== 'htdemucs_ft' &&
                              (draft.vocal_separator_engine || 'htdemucs') === m.engine_id
                            const isActiveAligner =
                              m.kind === 'aligner' && m.installed && Boolean(draft.surgical_phoneme_dip)
                            const canUse =
                              m.installed &&
                              group !== 'extra' &&
                              m.kind !== 'translator' &&
                              m.id !== 'htdemucs_ft' &&
                              !isActiveWhisper &&
                              !isActiveSep &&
                              !isActiveAligner
                            return (
                              <div
                                key={`${group}-${m.id}-${m.path}`}
                                className="rounded-xl bg-[var(--bg-elevated)]/60 border border-[var(--border-subtle)]/70 p-3 space-y-2"
                              >
                                <div className="flex items-start justify-between gap-3">
                                  <div className="min-w-0 flex-1 space-y-1">
                                    <div className="flex items-center gap-2 flex-wrap">
                                      <span className="text-[13px] font-semibold truncate">
                                        {m.name}
                                      </span>
                                      <span className="text-[11px] text-[var(--text-muted)] tabular-nums shrink-0">
                                        {m.installed ? fmtMb(m.size_mb) : `~${fmtMb(m.est_size_mb)}`}
                                      </span>
                                      {m.installed && (
                                        <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-[var(--success)]/15 text-[var(--success)]">
                                          Cached
                                        </span>
                                      )}
                                      {(isActiveWhisper || isActiveSep || isActiveAligner) && (
                                        <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-[#a855f7]/20 text-[#d8b4fe]">
                                          Active
                                        </span>
                                      )}
                                    </div>
                                    <div className="flex items-center gap-2 flex-wrap">
                                      {m.benchmark && (
                                        <span className="px-1.5 py-0.5 rounded bg-black/30 text-[10px] font-medium text-[var(--text-secondary)]">
                                          {m.benchmark}
                                        </span>
                                      )}
                                      {m.recommended_for && (
                                        <span className="text-[10.5px] font-medium text-[var(--accent)]">
                                          Best for: {m.recommended_for}
                                        </span>
                                      )}
                                    </div>
                                    <div className="text-[11px] text-[var(--text-muted)] leading-snug">
                                      {m.description}
                                    </div>
                                    {((m.pros && m.pros.length > 0) || (m.cons && m.cons.length > 0)) && (
                                      <div className="space-y-0.5 pt-0.5">
                                        {(m.pros || []).map((p) => (
                                          <div key={p} className="text-[10.5px] text-[var(--success)]/90 leading-snug">
                                            + {p}
                                          </div>
                                        ))}
                                        {(m.cons || []).map((c) => (
                                          <div key={c} className="text-[10.5px] text-[var(--warning)]/90 leading-snug">
                                            - {c}
                                          </div>
                                        ))}
                                      </div>
                                    )}
                                  </div>

                                  <div className="flex items-center gap-1.5 shrink-0">
                                    {canUse && (
                                      <button
                                        type="button"
                                        disabled={job.busy}
                                        onClick={async () => {
                                          const upd =
                                            m.kind === 'whisper'
                                              ? { whisper_model: m.id }
                                              : m.kind === 'aligner'
                                                ? { surgical_phoneme_dip: true }
                                                : { vocal_separator_engine: m.engine_id }
                                          setDraft((prev) => ({ ...prev, ...upd }))
                                          await onSave(upd)
                                          onToast(
                                            m.kind === 'aligner'
                                              ? `Enabled Surgical Phoneme Dip (${m.name}).`
                                              : `Switched to ${m.name}.`,
                                            'success'
                                          )
                                        }}
                                        className="h-8 px-2.5 inline-flex items-center gap-1 rounded-lg bg-[var(--accent)]/20 text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white text-xs font-semibold disabled:opacity-40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] transition-colors cursor-pointer"
                                      >
                                        {m.kind === 'aligner' ? 'Enable' : 'Use'}
                                      </button>
                                    )}
                                    {isDl ? (
                                      <button
                                        type="button"
                                        onClick={onCancel}
                                        className="h-8 px-3 inline-flex items-center gap-1.5 rounded-lg bg-[var(--danger)] text-white text-xs font-semibold cursor-pointer"
                                      >
                                        <Square className="w-3 h-3 fill-current" /> Cancel
                                      </button>
                                    ) : m.installed ? (
                                      <button
                                        type="button"
                                        disabled={job.busy || deletingId === (m.path || m.id)}
                                        onClick={async () => {
                                          const key = m.path || m.id
                                          setDeletingId(key)
                                          try {
                                            const res = await api.post<{
                                              freed_mb: number
                                              catalog: ModelCatalogResponse
                                            }>('/api/models/delete', {
                                              model_id: group === 'extra' ? undefined : m.id,
                                              path: m.path || undefined,
                                            })
                                            setCatalog(res.catalog)
                                            onRefreshRuntime()
                                            onToast(
                                              `Deleted ${m.name} (freed ${fmtMb(res.freed_mb)}).`,
                                              'success'
                                            )
                                          } catch (e: any) {
                                            onToast(e.message, 'error')
                                          } finally {
                                            setDeletingId('')
                                          }
                                        }}
                                        className="h-8 px-2.5 inline-flex items-center gap-1 rounded-lg bg-[var(--danger)]/15 text-[var(--danger)] hover:bg-[var(--danger)] hover:text-white text-xs font-semibold disabled:opacity-40 transition cursor-pointer"
                                        title={`Delete ${m.name} from cache`}
                                      >
                                        <Trash2 className="w-3.5 h-3.5" /> Delete
                                      </button>
                                    ) : (
                                      <button
                                        type="button"
                                        disabled={job.busy}
                                        onClick={() =>
                                          api
                                            .post('/api/models/download', { model_id: m.id })
                                            .catch((e) => onToast(e.message, 'error'))
                                        }
                                        className="h-8 px-3 inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] text-white text-xs font-semibold hover:bg-[var(--accent-hover)] disabled:opacity-40 cursor-pointer"
                                      >
                                        <Download className="w-3.5 h-3.5" /> Download
                                      </button>
                                    )}
                                  </div>
                                </div>

                                {isDl && (
                                  <div className="space-y-1">
                                    <div className="h-2 rounded-full bg-black/40 overflow-hidden">
                                      <div
                                        className="h-full bg-[var(--accent)] transition-[width] duration-200"
                                        style={{ width: `${Math.max(2, dl?.pct ?? job.progress)}%` }}
                                      />
                                    </div>
                                    <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)] tabular-nums">
                                      <span>
                                        {dl
                                          ? `${fmtMb(dl.downloaded_mb)} / ${fmtMb(dl.total_mb)}`
                                          : 'Starting download...'}
                                      </span>
                                      <span>
                                        {dl && dl.speed_mbps > 0 ? `${dl.speed_mbps.toFixed(1)} MB/s` : ''}
                                        {job.eta_label && !job.eta_label.includes('MB/s')
                                          ? ` · ${job.eta_label}`
                                          : dl && dl.eta_sec > 0
                                            ? ` · ETA ${dl.eta_sec}s`
                                            : ''}
                                      </span>
                                    </div>
                                  </div>
                                )}
                              </div>
                            )
                          })}
                        </div>
                      )
                    })}
                  </div>
                )}
              </div>
            </div>
          </div>
          )
        })()}

        {/* AUTOMATION TAB */}
        {tab === 'automation' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-start">
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
              <h2 className="text-sm font-semibold">Watch Folder & Updates</h2>
              <Toggle
                checked={Boolean(draft.watch_folder_enabled)}
                onChange={(v) => setField('watch_folder_enabled', v)}
                label="Auto-analyze new videos"
                description="Automatically queues finished videos dropped into the folder below"
              />
              <div className="flex gap-2">
                <input
                  type="text"
                  value={draft.watch_folder}
                  onChange={(e) => setField('watch_folder', e.target.value)}
                  placeholder="Watch folder path..."
                  className="flex-1 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm"
                />
                <button
                  type="button"
                  onClick={async () => {
                    const d = await nativePickFolder()
                    if (d) setField('watch_folder', d)
                  }}
                  className="h-10 w-10 inline-flex items-center justify-center rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] cursor-pointer"
                >
                  <FolderOpen className="w-4 h-4" />
                </button>
              </div>
              <div className="pt-4 border-t border-[var(--border-subtle)] flex items-center justify-between gap-3">
                <div>
                  <div className="text-[13.5px] font-medium">Software Updates</div>
                  <div className="text-xs text-[var(--text-muted)]">
                    Checks GitHub Releases for newer builds
                  </div>
                </div>
                <button
                  type="button"
                  onClick={onCheckUpdates}
                  className="h-10 px-4 rounded-xl bg-[var(--accent)] text-white text-sm font-semibold hover:bg-[var(--accent-hover)] cursor-pointer"
                >
                  Check for Updates
                </button>
              </div>
            </div>

            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
              <h2 className="text-sm font-semibold">Plex, Jellyfin & Discord</h2>
              <div className="space-y-3">
                <div className="space-y-1.5">
                  <span className="text-xs text-[var(--text-muted)]">Plex Server</span>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={draft.plex_url}
                      onChange={(e) => setField('plex_url', e.target.value)}
                      placeholder="http://127.0.0.1:32400"
                      className="flex-1 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm"
                    />
                    <input
                      type="password"
                      value={draft.plex_token}
                      onChange={(e) => setField('plex_token', e.target.value)}
                      placeholder="X-Plex-Token"
                      className="w-40 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm"
                    />
                    <button
                      type="button"
                      onClick={() => testServer('plex')}
                      className="h-10 px-4 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] text-sm font-medium cursor-pointer"
                    >
                      Test
                    </button>
                  </div>
                </div>

                <div className="space-y-1.5">
                  <span className="text-xs text-[var(--text-muted)]">Jellyfin Server</span>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={draft.jellyfin_url}
                      onChange={(e) => setField('jellyfin_url', e.target.value)}
                      placeholder="http://127.0.0.1:8096"
                      className="flex-1 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm"
                    />
                    <input
                      type="password"
                      value={draft.jellyfin_api_key}
                      onChange={(e) => setField('jellyfin_api_key', e.target.value)}
                      placeholder="API Key"
                      className="w-40 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm"
                    />
                    <button
                      type="button"
                      onClick={() => testServer('jellyfin')}
                      className="h-10 px-4 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] text-sm font-medium cursor-pointer"
                    >
                      Test
                    </button>
                  </div>
                </div>

                <div className="space-y-1.5">
                  <span className="text-xs text-[var(--text-muted)]">Discord Webhook</span>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={draft.discord_webhook}
                      onChange={(e) => setField('discord_webhook', e.target.value)}
                      placeholder="https://discord.com/api/webhooks/..."
                      className="flex-1 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm"
                    />
                    <button
                      type="button"
                      onClick={testDiscord}
                      className="h-10 px-4 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] text-sm font-medium cursor-pointer"
                    >
                      Test
                    </button>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
