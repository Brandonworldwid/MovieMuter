import { ArrowDown, ArrowUp, Film, Trash2, Type } from 'lucide-react'
import { formatTime, getTrailerThumbUrl } from '../lib/api'
import type { TrailerClipItem, TrailerSfxKind } from '../lib/types'

interface TrailerClipCardProps {
  item: TrailerClipItem
  index: number
  total: number
  movieDuration: number
  onUpdate: (id: string, patch: Partial<TrailerClipItem>) => void
  onMove: (index: number, delta: -1 | 1) => void
  onRemove: (id: string) => void
}

const ACT_BADGE: Record<number, string> = {
  1: 'bg-[#38bdf8]/15 text-[#7dd3fc] border-[#38bdf8]/30',
  2: 'bg-[#f59e0b]/15 text-[#fcd34d] border-[#f59e0b]/30',
  3: 'bg-[#f43f5e]/15 text-[#fda4af] border-[#f43f5e]/30',
}

export function TrailerClipCard({
  item, index, total, movieDuration, onUpdate, onMove, onRemove,
}: TrailerClipCardProps) {
  const isCard = item.kind === 'title_card'
  const actCls = ACT_BADGE[item.act] || ACT_BADGE[1]
  const dur = Math.max(0.4, isCard ? item.duration : item.end - item.start)

  return (
    <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3.5 flex flex-col sm:flex-row gap-3.5">
      {/* Thumbnail or Title Card preview */}
      {isCard ? (
        <div className="w-full sm:w-44 h-28 shrink-0 rounded-xl bg-black border border-white/15 flex flex-col items-center justify-center px-3 text-center select-none">
          <Type className="w-3.5 h-3.5 text-[var(--text-muted)] mb-1" />
          <div className="text-[11px] font-bold text-white tracking-wider uppercase line-clamp-2">
            {item.title_text || 'COMING SOON'}
          </div>
          {item.subtitle_text && (
            <div className="text-[9.5px] text-white/70 tracking-wide mt-0.5 truncate max-w-full">
              {item.subtitle_text}
            </div>
          )}
        </div>
      ) : (
        <div className="w-full sm:w-44 h-28 shrink-0 rounded-xl overflow-hidden bg-black/50 border border-[var(--border-subtle)] flex items-center justify-center">
          {item.thumb_file ? (
            <img
              src={getTrailerThumbUrl(item.thumb_file)}
              alt={`Clip ${index + 1} preview at ${formatTime(item.start)}`}
              className="w-full h-full object-cover"
            />
          ) : (
            <div className="flex flex-col items-center gap-1 text-[11px] text-[var(--text-muted)]">
              <Film className="w-4 h-4" />
              <span>{formatTime(item.start)}</span>
            </div>
          )}
        </div>
      )}

      {/* Content & controls */}
      <div className="flex-1 min-w-0 flex flex-col justify-between gap-2.5">
        <div className="flex items-start justify-between gap-2">
          <div className="space-y-1 min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-[11px] font-bold text-[var(--text-muted)] tabular-nums">#{index + 1}</span>
              <span className={`px-2 py-0.5 rounded-full border text-[10.5px] font-semibold ${actCls}`}>
                {item.act_label || `Act ${item.act}`}
              </span>
              <span className="px-1.5 py-0.5 rounded bg-black/30 text-[10.5px] font-semibold text-[var(--text-secondary)] tabular-nums">
                {dur.toFixed(1)}s
              </span>
              {!isCard && (
                <span className="text-[11px] text-[var(--text-muted)] tabular-nums">
                  {formatTime(item.start)} → {formatTime(item.end)}
                </span>
              )}
            </div>
            <div className="text-[11.5px] text-[var(--text-muted)] truncate">
              {item.quote ? `“${item.quote}”` : item.reason}
            </div>
          </div>

          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              disabled={index === 0}
              aria-label={`Move item ${index + 1} up`}
              onClick={() => onMove(index, -1)}
              className="h-7 w-7 inline-flex items-center justify-center rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] disabled:opacity-35 cursor-pointer"
            >
              <ArrowUp className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              disabled={index === total - 1}
              aria-label={`Move item ${index + 1} down`}
              onClick={() => onMove(index, 1)}
              className="h-7 w-7 inline-flex items-center justify-center rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] disabled:opacity-35 cursor-pointer"
            >
              <ArrowDown className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              aria-label={`Remove item ${index + 1}`}
              onClick={() => onRemove(item.id)}
              className="h-7 w-7 inline-flex items-center justify-center rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-[var(--danger)] hover:bg-[var(--danger)]/15 cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Editable fields */}
        <div className="flex items-end gap-2.5 flex-wrap text-xs">
          {isCard ? (
            <>
              <label htmlFor={`card-title-${item.id}`} className="space-y-0.5 flex-1 min-w-[120px]">
                <span className="text-[10.5px] text-[var(--text-muted)]">Title</span>
                <input
                  id={`card-title-${item.id}`}
                  type="text"
                  value={item.title_text}
                  onChange={(e) => onUpdate(item.id, { title_text: e.target.value })}
                  className="w-full h-8 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2 text-xs"
                />
              </label>
              <label htmlFor={`card-sub-${item.id}`} className="space-y-0.5 flex-1 min-w-[110px]">
                <span className="text-[10.5px] text-[var(--text-muted)]">Subtitle</span>
                <input
                  id={`card-sub-${item.id}`}
                  type="text"
                  value={item.subtitle_text}
                  onChange={(e) => onUpdate(item.id, { subtitle_text: e.target.value })}
                  className="w-full h-8 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2 text-xs"
                />
              </label>
              <label htmlFor={`card-dur-${item.id}`} className="space-y-0.5 w-20">
                <span className="text-[10.5px] text-[var(--text-muted)]">Sec</span>
                <input
                  id={`card-dur-${item.id}`}
                  type="number"
                  min={0.8}
                  max={10}
                  step={0.2}
                  value={item.duration}
                  onChange={(e) => onUpdate(item.id, { duration: Math.max(0.8, Math.min(10, Number(e.target.value) || 2.5)) })}
                  className="w-full h-8 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2 text-xs tabular-nums"
                />
              </label>
            </>
          ) : (
            <>
              <label htmlFor={`clip-start-${item.id}`} className="space-y-0.5 w-24">
                <span className="text-[10.5px] text-[var(--text-muted)]">Start (s)</span>
                <input
                  id={`clip-start-${item.id}`}
                  type="number"
                  min={0}
                  max={Math.max(0, movieDuration - 0.5)}
                  step={0.2}
                  value={item.start}
                  onChange={(e) => {
                    const nextStart = Math.max(0, Number(e.target.value) || 0)
                    const nextEnd = Math.max(nextStart + 0.5, item.end)
                    onUpdate(item.id, { start: Number(nextStart.toFixed(2)), end: Number(nextEnd.toFixed(2)), duration: Number((nextEnd - nextStart).toFixed(2)) })
                  }}
                  className="w-full h-8 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2 text-xs tabular-nums"
                />
              </label>
              <label htmlFor={`clip-end-${item.id}`} className="space-y-0.5 w-24">
                <span className="text-[10.5px] text-[var(--text-muted)]">End (s)</span>
                <input
                  id={`clip-end-${item.id}`}
                  type="number"
                  min={0.5}
                  max={Math.max(1, movieDuration)}
                  step={0.2}
                  value={item.end}
                  onChange={(e) => {
                    const rawEnd = Number(e.target.value) || item.start + 0.5
                    const clampedEnd = Math.min(movieDuration > 0 ? movieDuration : rawEnd, Math.max(item.start + 0.5, rawEnd))
                    onUpdate(item.id, { end: Number(clampedEnd.toFixed(2)), duration: Number((clampedEnd - item.start).toFixed(2)) })
                  }}
                  className="w-full h-8 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2 text-xs tabular-nums"
                />
              </label>
            </>
          )}

          <label htmlFor={`clip-sfx-${item.id}`} className="space-y-0.5 w-28">
            <span className="text-[10.5px] text-[var(--text-muted)]">SFX Cue</span>
            <select
              id={`clip-sfx-${item.id}`}
              value={item.sfx}
              onChange={(e) => onUpdate(item.id, { sfx: e.target.value as TrailerSfxKind })}
              className="w-full h-8 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2 text-xs"
            >
              <option value="none">None</option>
              <option value="boom">Boom</option>
              <option value="riser">Riser</option>
              <option value="whoosh">Whoosh</option>
            </select>
          </label>
        </div>
      </div>
    </div>
  )
}
