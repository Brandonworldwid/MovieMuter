import { CheckCircle2, Gauge, Square } from 'lucide-react'
import { api } from '../lib/api'
import type { JobState, SettingsMap } from '../lib/types'

interface HardwareBenchmarkCardProps {
  job: JobState
  onApplyUpdate: (upd: Partial<SettingsMap>) => Promise<void>
  onCancel: () => void
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void
}

export function HardwareBenchmarkCard({
  job,
  onApplyUpdate,
  onCancel,
  onToast,
}: HardwareBenchmarkCardProps) {
  return (
    <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-3.5">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div>
          <h2 className="text-sm font-semibold flex items-center gap-2">
            <Gauge className="w-4 h-4 text-[var(--accent)]" />
            15s Auto-Tune Hardware Benchmark
          </h2>
          <p className="text-xs text-[var(--text-muted)] mt-0.5">
            Measures GPU/CPU speed and recommends optimal Whisper &amp; audio settings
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
                .catch((e: unknown) =>
                  onToast(e instanceof Error ? e.message : 'Benchmark failed', 'error')
                )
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
              await onApplyUpdate(rec)
              onToast('Applied recommended hardware settings.', 'success')
            }}
            className="h-9 px-4 inline-flex items-center gap-1.5 rounded-xl bg-[var(--success)] text-black font-semibold hover:brightness-110 disabled:opacity-40 cursor-pointer"
          >
            <CheckCircle2 className="w-3.5 h-3.5" /> Apply Recommended Settings
          </button>
        </div>
      )}
    </div>
  )
}
