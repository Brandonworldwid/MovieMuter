import { useEffect, useState } from 'react'
import {
  Bell,
  Cpu,
  Download,
  FolderOpen,
  RefreshCw,
  Save,
  Sliders,
  Trash2,
  Volume2,
} from 'lucide-react'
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

  const setField = <K extends keyof SettingsMap>(key: K, val: SettingsMap[K]) => {
    setDraft((prev) => ({ ...prev, [key]: val }))
  }

  const handleSave = async () => {
    setSaving(true)
    try {
      const updates: Partial<SettingsMap> = {
        ...draft,
        filter_words: filterText.split(/\r?\n|,/).map((s) => s.trim()).filter(Boolean),
        allowlist_phrases: allowText.split(/\r?\n|,/).map((s) => s.trim()).filter(Boolean),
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
    <div className="h-full flex flex-col gap-4 p-5 overflow-y-auto">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div className="inline-flex rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-1 gap-1">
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
              className={`flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold transition cursor-pointer ${
                tab === id ? 'bg-[var(--accent)] text-white' : 'text-[var(--text-muted)] hover:text-white'
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {label}
            </button>
          ))}
        </div>

        <button
          disabled={saving}
          onClick={handleSave}
          className="flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold bg-[var(--success)] text-black hover:brightness-110 disabled:opacity-50 cursor-pointer"
        >
          <Save className="w-3.5 h-3.5" />
          {saving ? 'Saving...' : 'Save Settings'}
        </button>
      </div>

      {/* GENERAL TAB */}
      {tab === 'general' && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Filter Word List (one per line)
            </h3>
            <textarea
              value={filterText}
              onChange={(e) => setFilterText(e.target.value)}
              rows={9}
              className="w-full rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] p-3 text-xs font-mono focus:outline-none focus:border-[var(--accent)]"
            />
            <div className="space-y-2 pt-2 border-t border-[var(--border-subtle)]">
              <div className="text-xs font-medium text-[var(--text-muted)]">Custom Presets</div>
              <div className="flex flex-wrap gap-1.5">
                {Object.keys(presets)
                  .filter((n) => n !== 'Clean' && n !== 'DreamClean')
                  .map((n) => (
                    <span key={n} className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[var(--bg-elevated)] text-xs">
                      {n}
                      <button onClick={() => onDeletePreset(n)} className="text-[var(--text-muted)] hover:text-[var(--danger)] cursor-pointer">
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </span>
                  ))}
                {Object.keys(presets).length <= 2 && (
                  <span className="text-[11px] text-[var(--text-muted)] italic">No custom presets yet.</span>
                )}
              </div>
            </div>
          </div>

          <div className="space-y-4">
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  Allowlist Phrases
                </h3>
                <label className="flex items-center gap-2 text-xs cursor-pointer">
                  <input
                    type="checkbox"
                    checked={Boolean(draft.allowlist_enabled)}
                    onChange={(e) => setField('allowlist_enabled', e.target.checked)}
                  />
                  Enabled
                </label>
              </div>
              <textarea
                value={allowText}
                onChange={(e) => setAllowText(e.target.value)}
                rows={5}
                className="w-full rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] p-3 text-xs font-mono focus:outline-none focus:border-[var(--accent)]"
              />
            </div>

            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 grid grid-cols-2 gap-3 text-xs">
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Theme</span>
                <select value={draft.theme} onChange={(e) => setField('theme', e.target.value)} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2">
                  <option value="dark_gray">Dark Studio</option>
                  <option value="midnight">Midnight Blue</option>
                  <option value="slate">Emerald Slate</option>
                  <option value="purple">Royal Violet</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Session Log Format</span>
                <select value={draft.log_format} onChange={(e) => setField('log_format', e.target.value)} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2">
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
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4 text-xs">
          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Censor Effect & Timing
            </h3>
            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Mute Effect</span>
                <select value={draft.mute_mode} onChange={(e) => setField('mute_mode', e.target.value)} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2">
                  <option value="silence">Silence</option>
                  <option value="reverse">Reverse-Vocal Scramble</option>
                  <option value="muffle">350 Hz Low-Pass Muffle</option>
                  <option value="bleep">1 kHz Bleep</option>
                  <option value="soft_chime">Soft Chime</option>
                  <option value="custom_wav">Custom .WAV</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Bleep Style</span>
                <select value={draft.bleep_style} onChange={(e) => setField('bleep_style', e.target.value)} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2">
                  <option value="1000hz">1000 Hz Classic</option>
                  <option value="soft_chime">Soft Chime</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Start Padding (s)</span>
                <input type="number" step={0.02} value={draft.start_padding} onChange={(e) => setField('start_padding', Number(e.target.value))} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2 tabular-nums" />
              </label>
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">End Padding (s)</span>
                <input type="number" step={0.02} value={draft.end_padding} onChange={(e) => setField('end_padding', Number(e.target.value))} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2 tabular-nums" />
              </label>
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Fade Duration (s)</span>
                <input type="number" step={0.02} value={draft.fade_duration} onChange={(e) => setField('fade_duration', Number(e.target.value))} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2 tabular-nums" />
              </label>
            </div>
            <div className="flex gap-2">
              <input value={draft.custom_bleep_wav} onChange={(e) => setField('custom_bleep_wav', e.target.value)} placeholder="Custom censor sound (.wav)..." className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-2" />
              <button
                onClick={async () => {
                  const f = await nativePickFiles('Select Custom .WAV', ['WAV Audio (*.wav)'], false)
                  if (f[0]) setField('custom_bleep_wav', f[0])
                }}
                className="px-3 py-2 rounded-lg bg-[var(--bg-elevated)] cursor-pointer"
              >
                Browse
              </button>
            </div>
          </div>

          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Output Tracks, Subtitles & Backups
            </h3>
            {(
              [
                ['auto_censor_subtitles', 'Auto-censor embedded/sidecar text subtitles'],
                ['hybrid_subtitle_crosscheck', 'Hybrid subtitle cross-check for missed profanity'],
                ['export_edl_report', 'Export .EDL & _CleanReport.md summary'],
                ['enable_verification', 'Run fast clip-only Step 4 verification'],
                ['keep_other_audio_tracks', 'Keep other audio tracks (stream-copy)'],
                ['keep_original_selected_track', 'Multi-version mode: also keep original selected track'],
                ['keep_subtitles', 'Keep subtitle tracks in output'],
                ['audio_backup_enabled', 'Back up original audio track before muting'],
                ['use_nvenc', 'Prefer NVENC when re-encoding'],
              ] as const
            ).map(([key, label]) => (
              <label key={key} className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(draft[key])}
                  onChange={(e) => setField(key, e.target.checked)}
                />
                {label}
              </label>
            ))}
            <div className="flex gap-2 pt-2">
              <input value={draft.audio_backup_dir} onChange={(e) => setField('audio_backup_dir', e.target.value)} placeholder="Backup folder (blank = AppData default)" className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5" />
              <button onClick={async () => { const d = await nativePickFolder(); if (d) setField('audio_backup_dir', d) }} className="p-2 rounded-lg bg-[var(--bg-elevated)] cursor-pointer">
                <FolderOpen className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* AI & RUNTIMES TAB */}
      {tab === 'ai' && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 text-xs">
          <div className="xl:col-span-6 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Whisper Transcription Settings
            </h3>
            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Model</span>
                <select value={draft.whisper_model} onChange={(e) => setField('whisper_model', e.target.value)} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2">
                  <option value="large-v3">large-v3 (Highest accuracy)</option>
                  <option value="large-v3-turbo">large-v3-turbo (Fastest)</option>
                  <option value="medium.en">medium.en</option>
                  <option value="small.en">small.en</option>
                  <option value="base.en">base.en</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Speech Capture</span>
                <select value={draft.speech_capture_mode} onChange={(e) => setField('speech_capture_mode', e.target.value)} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2">
                  <option value="balanced">Balanced (VAD 0.35)</option>
                  <option value="sensitive">Sensitive (VAD 0.20)</option>
                  <option value="max_capture">Max Capture (VAD 0.08)</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Language</span>
                <input value={draft.language} onChange={(e) => setField('language', e.target.value)} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2" />
              </label>
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Fuzzy Threshold</span>
                <input type="number" step={0.02} min={0.6} max={1} value={draft.fuzzy_threshold} onChange={(e) => setField('fuzzy_threshold', Number(e.target.value))} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2 tabular-nums" />
              </label>
            </div>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={Boolean(draft.fuzzy_matching)} onChange={(e) => setField('fuzzy_matching', e.target.checked)} />
              Enable fuzzy word matching
            </label>
            <label className="space-y-1 block">
              <span className="text-[var(--text-muted)]">Initial Prompt</span>
              <input value={draft.initial_prompt} onChange={(e) => setField('initial_prompt', e.target.value)} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-2" />
            </label>
            <div className="flex gap-2">
              <input value={draft.model_cache_dir} onChange={(e) => setField('model_cache_dir', e.target.value)} placeholder="Whisper model cache dir (optional)..." className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5" />
              <button onClick={async () => { const d = await nativePickFolder(); if (d) setField('model_cache_dir', d) }} className="p-2 rounded-lg bg-[var(--bg-elevated)] cursor-pointer"><FolderOpen className="w-4 h-4" /></button>
            </div>
            <div className="flex gap-2">
              <input value={draft.htdemucs_cache_dir} onChange={(e) => setField('htdemucs_cache_dir', e.target.value)} placeholder="HTDemucs cache dir (optional)..." className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5" />
              <button onClick={async () => { const d = await nativePickFolder(); if (d) setField('htdemucs_cache_dir', d) }} className="p-2 rounded-lg bg-[var(--bg-elevated)] cursor-pointer"><FolderOpen className="w-4 h-4" /></button>
            </div>
          </div>

          <div className="xl:col-span-6 space-y-4">
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  GPU & Vocal AI Runtimes
                </h3>
                <button onClick={onRefreshRuntime} className="flex items-center gap-1 text-[11px] text-[var(--accent)] cursor-pointer">
                  <RefreshCw className="w-3 h-3" /> Refresh
                </button>
              </div>
              <div className="flex items-center justify-between rounded-xl bg-[var(--bg-elevated)]/60 p-3">
                <div>
                  <div className="font-semibold">NVIDIA CUDA 12 / cuDNN 9</div>
                  <div className="text-[11px] text-[var(--text-muted)]">Official PyPI wheels with SHA-256 verification</div>
                </div>
                {runtime?.cuda_installed ? (
                  <span className="text-[var(--success)] font-semibold">Installed</span>
                ) : (
                  <button disabled={job.busy} onClick={onInstallCuda} className="flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[var(--accent)] text-white font-semibold disabled:opacity-40 cursor-pointer">
                    <Download className="w-3.5 h-3.5" /> Install
                  </button>
                )}
              </div>
              <div className="flex items-center justify-between rounded-xl bg-[var(--bg-elevated)]/60 p-3">
                <div>
                  <div className="font-semibold">HTDemucs AI Engine</div>
                  <div className="text-[11px] text-[var(--text-muted)]">
                    {runtime?.htdemucs?.available
                      ? `Ready${runtime.htdemucs.gpu_name ? ` (${runtime.htdemucs.gpu_name})` : ''}`
                      : 'PyTorch + demucs 4.1.0 isolated runtime'}
                  </div>
                </div>
                {runtime?.htdemucs?.available ? (
                  <span className="text-[var(--success)] font-semibold">Ready</span>
                ) : (
                  <button disabled={job.busy} onClick={onInstallDemucs} className="flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[#7e22ce] text-white font-semibold disabled:opacity-40 cursor-pointer">
                    <Download className="w-3.5 h-3.5" /> Install
                  </button>
                )}
              </div>
            </div>

            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-2.5">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Cached Whisper Models ({runtime?.whisper_models?.length || 0})
              </h3>
              {(runtime?.whisper_models || []).length === 0 ? (
                <p className="text-[11px] text-[var(--text-muted)] italic">Models download automatically on first run.</p>
              ) : (
                <div className="space-y-1.5 max-h-40 overflow-y-auto">
                  {runtime!.whisper_models.map((m) => (
                    <div key={m.path} className="flex items-center justify-between px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)]/60">
                      <span className="truncate font-mono text-[11px]">{m.id}</span>
                      <span className="text-[11px] text-[var(--text-muted)] tabular-nums shrink-0 ml-2">
                        {m.size_mb >= 1024 ? `${(m.size_mb / 1024).toFixed(2)} GB` : `${m.size_mb} MB`}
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
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4 text-xs">
          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Watch Folder & Updates
            </h3>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={Boolean(draft.watch_folder_enabled)} onChange={(e) => setField('watch_folder_enabled', e.target.checked)} />
              Auto-analyze new videos dropped in Watch Folder
            </label>
            <div className="flex gap-2">
              <input value={draft.watch_folder} onChange={(e) => setField('watch_folder', e.target.value)} placeholder="Watch folder path..." className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-2" />
              <button onClick={async () => { const d = await nativePickFolder(); if (d) setField('watch_folder', d) }} className="p-2 rounded-lg bg-[var(--bg-elevated)] cursor-pointer"><FolderOpen className="w-4 h-4" /></button>
            </div>
            <div className="pt-3 border-t border-[var(--border-subtle)] flex items-center justify-between">
              <span className="text-[var(--text-muted)]">Check GitHub Releases for newer builds</span>
              <button onClick={onCheckUpdates} className="px-3.5 py-2 rounded-lg bg-[var(--accent)] text-white font-semibold cursor-pointer">
                Check for Updates
              </button>
            </div>
          </div>

          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Plex, Jellyfin & Discord
            </h3>
            <div className="grid grid-cols-1 gap-2">
              <div className="flex gap-2">
                <input value={draft.plex_url} onChange={(e) => setField('plex_url', e.target.value)} placeholder="Plex URL (http://127.0.0.1:32400)" className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5" />
                <input type="password" value={draft.plex_token} onChange={(e) => setField('plex_token', e.target.value)} placeholder="X-Plex-Token" className="w-40 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5" />
                <button onClick={() => testServer('plex')} className="px-3 py-1.5 rounded-lg bg-[var(--bg-elevated)] cursor-pointer">Test</button>
              </div>
              <div className="flex gap-2">
                <input value={draft.jellyfin_url} onChange={(e) => setField('jellyfin_url', e.target.value)} placeholder="Jellyfin URL (http://127.0.0.1:8096)" className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5" />
                <input type="password" value={draft.jellyfin_api_key} onChange={(e) => setField('jellyfin_api_key', e.target.value)} placeholder="API Key" className="w-40 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5" />
                <button onClick={() => testServer('jellyfin')} className="px-3 py-1.5 rounded-lg bg-[var(--bg-elevated)] cursor-pointer">Test</button>
              </div>
              <div className="flex gap-2">
                <input value={draft.discord_webhook} onChange={(e) => setField('discord_webhook', e.target.value)} placeholder="Discord Webhook URL..." className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5" />
                <button onClick={testDiscord} className="px-3 py-1.5 rounded-lg bg-[var(--bg-elevated)] cursor-pointer">Test</button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
