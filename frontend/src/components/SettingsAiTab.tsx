import { CheckCircle2, Download, FolderOpen, RefreshCw } from 'lucide-react'
import { api, nativePickFolder } from '../lib/api'
import type { JobState, RuntimeStatus, SettingsMap } from '../lib/types'
import { HardwareBenchmarkCard } from './HardwareBenchmarkCard'
import { ModelCacheManagerCard } from './ModelCacheManagerCard'
import { SeparatorEnginesCard } from './SeparatorEnginesCard'
import { Toggle } from './Toggle'

interface SettingsAiTabProps {
  draft: SettingsMap
  setField: <K extends keyof SettingsMap>(key: K, val: SettingsMap[K]) => void
  onApplyUpdate: (upd: Partial<SettingsMap>) => Promise<void>
  runtime: RuntimeStatus | null
  job: JobState
  onInstallCuda: () => void
  onInstallDemucs: () => void
  onRefreshRuntime: () => void
  onCancel: () => void
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void
}

export function SettingsAiTab({
  draft,
  setField,
  onApplyUpdate,
  runtime,
  job,
  onInstallCuda,
  onInstallDemucs,
  onRefreshRuntime,
  onCancel,
  onToast,
}: SettingsAiTabProps) {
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
                aria-label="Choose Whisper model cache folder"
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
                aria-label="Choose HTDemucs cache folder"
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

        <SeparatorEnginesCard
          draft={draft}
          setField={setField}
          runtime={runtime}
          job={job}
          onToast={onToast}
        />
      </div>

      <div className="lg:col-span-6 space-y-5">
        <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-3.5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">GPU &amp; Vocal AI Runtimes</h2>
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

        <HardwareBenchmarkCard
          job={job}
          onApplyUpdate={onApplyUpdate}
          onCancel={onCancel}
          onToast={onToast}
        />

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

        <ModelCacheManagerCard
          draft={draft}
          job={job}
          onApplyUpdate={onApplyUpdate}
          onRefreshRuntime={onRefreshRuntime}
          onCancel={onCancel}
          onToast={onToast}
        />
      </div>
    </div>
  )
}
