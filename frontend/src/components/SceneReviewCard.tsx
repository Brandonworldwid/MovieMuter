import { useState } from 'react'
import { Eye, EyeOff, ShieldAlert, SquareActivity, VolumeX, Zap } from 'lucide-react'
import { formatTime, getSceneGuardThumbUrl } from '../lib/api'
import type { SceneGuardAction, SceneGuardScene } from '../lib/types'

interface SceneReviewCardProps {
  scene: SceneGuardScene
  onChangeAction: (id: string, action: SceneGuardAction) => void
  onToggleMute: (id: string, mute: boolean) => void
}

const CATEGORY_META: Record<string, { label: string; cls: string; icon: 'nudity' | 'violence' | 'strobe' }> = {
  nudity: {
    label: 'Nudity / Explicit',
    cls: 'bg-[#f43f5e]/15 text-[#fb7185] border-[#f43f5e]/30',
    icon: 'nudity',
  },
  violence: {
    label: 'Violence / Gore',
    cls: 'bg-[#f97316]/15 text-[#fdba74] border-[#f97316]/30',
    icon: 'violence',
  },
  strobe: {
    label: 'Strobe / Flash',
    cls: 'bg-[#eab308]/15 text-[#fde047] border-[#eab308]/30',
    icon: 'strobe',
  },
}

export function SceneReviewCard({
  scene,
  onChangeAction,
  onToggleMute,
}: SceneReviewCardProps) {
  const [revealed, setRevealed] = useState(false)
  const meta = CATEGORY_META[scene.category] || {
    label: scene.category,
    cls: 'bg-white/10 text-[var(--text-secondary)] border-[var(--border-subtle)]',
    icon: 'nudity',
  }
  const hasBoxes = scene.boxes && scene.boxes.length > 0
  const dismissed = scene.action === 'dismiss'

  return (
    <div
      className={`rounded-2xl border p-3.5 flex flex-col sm:flex-row gap-4 transition-colors ${
        dismissed
          ? 'border-[var(--border-subtle)]/60 bg-[var(--bg-elevated)]/30 opacity-65'
          : 'border-[var(--border-subtle)] bg-[var(--bg-surface)]'
      }`}
    >
      {/* Privacy-blurred thumbnail */}
      <div className="relative w-full sm:w-44 h-28 shrink-0 rounded-xl overflow-hidden bg-black/50 border border-[var(--border-subtle)]">
        {scene.thumb_file ? (
          <img
            src={getSceneGuardThumbUrl(scene.thumb_file)}
            alt={`Flagged ${meta.label} scene at ${formatTime(scene.peak_time)}`}
            className={`w-full h-full object-cover transition-transform duration-200 ${
              revealed ? 'scale-100' : 'blur-xl scale-110'
            }`}
          />
        ) : (
          <div className="w-full h-full flex items-center justify-center text-xs text-[var(--text-muted)]">
            No preview
          </div>
        )}
        {scene.thumb_file && (
          <button
            type="button"
            onClick={() => setRevealed((r) => !r)}
            aria-label={
              revealed
                ? `Hide preview frame for scene ${scene.id}`
                : `Peek at preview frame for scene ${scene.id}`
            }
            className="absolute bottom-2 right-2 h-8 px-2.5 inline-flex items-center gap-1.5 rounded-lg bg-black/75 text-white text-[11px] font-semibold hover:bg-black/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] cursor-pointer"
          >
            {revealed ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
            {revealed ? 'Hide' : 'Peek'}
          </button>
        )}
      </div>

      {/* Metadata & action controls */}
      <div className="flex-1 min-w-0 flex flex-col justify-between gap-3">
        <div className="space-y-1.5">
          <div className="flex items-center gap-2 flex-wrap">
            <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border text-[11px] font-semibold ${meta.cls}`}>
              {meta.icon === 'strobe' ? (
                <Zap className="w-3 h-3" />
              ) : meta.icon === 'violence' ? (
                <SquareActivity className="w-3 h-3" />
              ) : (
                <ShieldAlert className="w-3 h-3" />
              )}
              {meta.label}
            </span>
            <span className="text-xs font-semibold tabular-nums text-[var(--text-primary)]">
              {formatTime(scene.start)} → {formatTime(scene.end)}
            </span>
            <span className="text-[11px] text-[var(--text-muted)] tabular-nums">
              ({(scene.end - scene.start).toFixed(1)}s)
            </span>
            <span className="px-1.5 py-0.5 rounded bg-black/30 text-[10.5px] font-medium text-[var(--text-secondary)] tabular-nums">
              {Math.round(scene.confidence * 100)}% conf
            </span>
            {hasBoxes && (
              <span className="px-1.5 py-0.5 rounded bg-[var(--accent)]/15 text-[10.5px] font-medium text-[var(--accent)]">
                Region box
              </span>
            )}
          </div>
          <div className="text-[11.5px] text-[var(--text-muted)] truncate">
            Trigger: {scene.label} · Peak at {formatTime(scene.peak_time)}
          </div>
        </div>

        <div className="flex items-center gap-3 flex-wrap">
          <label className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
            <span>Action</span>
            <select
              value={scene.action}
              onChange={(e) => onChangeAction(scene.id, e.target.value as SceneGuardAction)}
              className="h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 text-xs font-medium text-[var(--text-primary)]"
            >
              {hasBoxes && <option value="box_blur">Smart Box Blur</option>}
              <option value="full_blur">Full-Frame Blur</option>
              <option value="blackout">Blackout Screen</option>
              <option value="cut">Cut / Skip Scene</option>
              <option value="edl_chapter">EDL / Chapter Only</option>
              <option value="dismiss">Dismiss (Keep)</option>
            </select>
          </label>

          {scene.action === 'blackout' && (
            <label className="inline-flex items-center gap-1.5 text-xs text-[var(--text-secondary)] cursor-pointer">
              <input
                type="checkbox"
                checked={scene.mute_audio}
                onChange={(e) => onToggleMute(scene.id, e.target.checked)}
                className="accent-[var(--accent)]"
              />
              <VolumeX className="w-3.5 h-3.5 text-[var(--text-muted)]" />
              Mute audio
            </label>
          )}
        </div>
      </div>
    </div>
  )
}
