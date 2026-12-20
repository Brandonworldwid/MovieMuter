import { useEffect, useMemo, useState } from 'react'
import {
  Bell,
  CheckCircle2,
  Cpu,
  Download,
  FolderOpen,
  HardDrive,
  RefreshCw,
  Save,
  Sliders,
  Trash2,
  Volume2,
} from 'lucide-react'
import { PageHeader } from '../components/PageHeader'
import { Toggle } from '../components/Toggle'
import { api, nativePickFiles, nativePickFolder } from '../lib/api'
import type { JobState, RuntimeStatus, SettingsMap } from '../lib/types'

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
  onCheckUpdates: () => void
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void
}

type SetTab = 'general' | 'audio' | 'ai' | 'automation'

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
  onCheckUpdates,
  onToast,
}: SettingsPageProps) {
  const [tab, setTab] = useState<SetTab>('general')
  const [draft, setDraft] = useState<SettingsMap>(settings)
  const [filterText, setFilterText] = useState((settings.filter_words || []).join('\n'))
  const [allowText, setAllowText] = useState((settings.allowlist_phrases || []).join('\n'))
  const [saving, setSaving] = useState(false)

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
              <div className="grid grid-cols-2 gap-3.5 text-[13px]">
                <label className="space-y-1.5">
                  <span className="text-xs text-[var(--text-muted)]">Mute Effect</span>
                  <select
                    value={draft.mute_mode}
                    onChange={(e) => setField('mute_mode', e.target.value)}
                    className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3"
                  >
                    <option value="silence">Silence</option>
                    <option value="reverse">Reverse-Vocal Scramble</option>
                    <option value="muffle">350 Hz Low-Pass Muffle</option>
                    <option value="bleep">1 kHz Bleep</option>
                    <option value="soft_chime">Soft Chime</option>
                    <option value="custom_wav">Custom .WAV</option>
                  </select>
                </label>
                <label className="space-y-1.5">
                  <span className="text-xs text-[var(--text-muted)]">Bleep Style</span>
                  <select
                    value={draft.bleep_style}
                    onChange={(e) => setField('bleep_style', e.target.value)}
                    className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3"
                  >
                    <option value="1000hz">1000 Hz Classic</option>
                    <option value="soft_chime">Soft Chime</option>
                  </select>
                </label>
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
                    onClick={async () => {
                      const f = await nativePickFiles(
                        'Select Custom .WAV',
                        ['WAV Audio (*.wav)'],
                        false
                      )
                      if (f[0]) setField('custom_bleep_wav', f[0])
                    }}
                    className="h-10 px-4 rounded-xl text-sm font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] cursor-pointer"
                  >
                    Browse
                  </button>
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
        {tab === 'ai' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            <div className="lg:col-span-6 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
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

            <div className="lg:col-span-6 space-y-5">
              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-3.5">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold">GPU & Vocal AI Runtimes</h2>
                  <button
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
                      disabled={job.busy}
                      onClick={onInstallDemucs}
                      className="h-9 px-4 inline-flex items-center gap-1.5 rounded-xl bg-[#7e22ce] text-white text-xs font-semibold disabled:opacity-40 cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5" /> Install
                    </button>
                  )}
                </div>
              </div>

              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-3">
                <h2 className="text-sm font-semibold flex items-center gap-2">
                  <HardDrive className="w-4 h-4 text-[var(--accent)]" />
                  Cached Whisper Models ({runtime?.whisper_models?.length || 0})
                </h2>
                {(runtime?.whisper_models || []).length === 0 ? (
                  <p className="text-xs text-[var(--text-muted)] italic py-3">
                    Models download automatically on first run.
                  </p>
                ) : (
                  <div className="space-y-2 max-h-56 overflow-y-auto pr-1">
                    {runtime!.whisper_models.map((m) => (
                      <div
                        key={m.path}
                        className="flex items-center justify-between px-3.5 py-2.5 rounded-xl bg-[var(--bg-elevated)]/65 border border-[var(--border-subtle)]/60"
                      >
                        <span className="truncate font-mono text-xs">{m.id}</span>
                        <span className="text-xs text-[var(--text-muted)] tabular-nums shrink-0 ml-3 font-medium">
                          {m.size_mb >= 1024
                            ? `${(m.size_mb / 1024).toFixed(2)} GB`
                            : `${m.size_mb} MB`}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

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
