import { useCallback, useEffect, useRef, useState } from 'react'
import { Download, HardDrive, RefreshCw, Square, Trash2, Zap } from 'lucide-react'
import { api } from '../lib/api'
import type {
  JobState,
  ModelCatalogItem,
  ModelCatalogResponse,
  SettingsMap,
} from '../lib/types'

const fmtMb = (mb: number) => (mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${mb.toFixed(0)} MB`)

const GROUPS = [
  ['cinema_dnr', 'Cinema DnR Models (Film & TV — Dialogue / Music / SFX)'],
  ['music_vocal', 'Music & Vocal Models'],
  ['aligner', 'Phoneme Alignment Models (CTC Forced Alignment)'],
  ['translator', 'Offline Translation Models (NLLB-200)'],
  ['vision', 'Visual Scene Guard Models (ONNX Nudity & Violence)'],
  ['whisper', 'Whisper Speech Models'],
  ['extra', 'Other Cached Models'],
] as const

interface ModelCacheManagerCardProps {
  draft: SettingsMap
  job: JobState
  onApplyUpdate: (upd: Partial<SettingsMap>) => Promise<void>
  onRefreshRuntime: () => void
  onCancel: () => void
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void
}

export function ModelCacheManagerCard({
  draft,
  job,
  onApplyUpdate,
  onRefreshRuntime,
  onCancel,
  onToast,
}: ModelCacheManagerCardProps) {
  const [catalog, setCatalog] = useState<ModelCatalogResponse | null>(null)
  const [deletingId, setDeletingId] = useState('')
  const prevJobTypeRef = useRef(job.job_type)

  const refreshCatalog = useCallback(async () => {
    try {
      const res = await api.get<ModelCatalogResponse>('/api/models/catalog')
      setCatalog(res)
    } catch (err) {
      console.warn('Failed to refresh model catalog:', err)
    }
  }, [])

  useEffect(() => {
    refreshCatalog()
  }, [refreshCatalog])

  useEffect(() => {
    const prevType = prevJobTypeRef.current
    prevJobTypeRef.current = job.job_type
    if (prevType === 'model_download' && !job.busy) {
      refreshCatalog()
    }
  }, [job.busy, job.job_type, refreshCatalog])

  return (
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
          {GROUPS.map(([group, heading]) => {
            const items: ModelCatalogItem[] =
              group === 'extra'
                ? catalog.extra_models
                : group === 'music_vocal'
                  ? catalog.models.filter((m) => m.kind === 'music_vocal' || m.kind === 'htdemucs')
                  : catalog.models.filter((m) => m.kind === group)
            if (items.length === 0) return null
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
                    m.kind !== 'vision' &&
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
                            <span className="text-[13px] font-semibold truncate">{m.name}</span>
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
                                await onApplyUpdate(upd)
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
                                } catch (e: unknown) {
                                  onToast(e instanceof Error ? e.message : 'Delete failed', 'error')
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
                                  .catch((e: unknown) =>
                                    onToast(e instanceof Error ? e.message : 'Download failed', 'error')
                                  )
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
  )
}
