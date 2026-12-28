import { Clapperboard, Film, FolderOpen, Music, Sparkles, Square, X } from 'lucide-react'
import { basename, nativePickFiles } from '../lib/api'
import type { JobState, TrailerStyle } from '../lib/types'
import { Toggle } from './Toggle'

interface TrailerControlsProps {
  videoPath: string
  setVideoPath: (p: string) => void
  currentMovie: string
  latestOutputFile: string
  style: TrailerStyle
  setStyle: (s: TrailerStyle) => void
  targetDuration: number
  setTargetDuration: (d: number) => void
  spoilerSafe: boolean
  setSpoilerSafe: (v: boolean) => void
  titleText: string
  setTitleText: (v: string) => void
  taglineText: string
  setTaglineText: (v: string) => void
  includeTitleCards: boolean
  setIncludeTitleCards: (v: boolean) => void
  sfxEnabled: boolean
  setSfxEnabled: (v: boolean) => void
  musicPath: string
  setMusicPath: (p: string) => void
  musicVolume: number
  setMusicVolume: (v: number) => void
  outputFormat: 'mp4' | 'mkv'
  setOutputFormat: (fmt: 'mp4' | 'mkv') => void
  job: JobState
  isBusyTrailer: boolean
  onGenerate: () => void
  onCancel: () => void
}

const STYLE_OPTIONS: { id: TrailerStyle; label: string; desc: string }[] = [
  { id: 'epic_action', label: 'Epic Action', desc: 'Balanced hook, tension build, rapid climax' },
  { id: 'dramatic_story', label: 'Dramatic Story', desc: 'Longer dialogue beats and emotional arcs' },
  { id: 'fast_teaser', label: 'Fast Teaser', desc: 'Quick high-energy cuts for maximum hype' },
]

const LENGTH_OPTIONS = [30, 60, 90, 120]

export function TrailerControls(props: TrailerControlsProps) {
  const {
    videoPath, setVideoPath, currentMovie, latestOutputFile,
    style, setStyle, targetDuration, setTargetDuration,
    spoilerSafe, setSpoilerSafe, titleText, setTitleText,
    taglineText, setTaglineText, includeTitleCards, setIncludeTitleCards,
    sfxEnabled, setSfxEnabled, musicPath, setMusicPath,
    musicVolume, setMusicVolume, outputFormat, setOutputFormat,
    job, isBusyTrailer, onGenerate, onCancel,
  } = props

  return (
    <div className="lg:col-span-5 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
      <div className="space-y-2">
        <label htmlFor="trailer-video-input" className="text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider">
          Source Movie / Video
        </label>
        <div className="flex gap-2">
          <input
            id="trailer-video-input"
            type="text"
            value={videoPath}
            onChange={(e) => setVideoPath(e.target.value)}
            placeholder="Select a movie or video file..."
            className="flex-1 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm"
          />
          <button
            type="button"
            aria-label="Browse for source video file"
            onClick={async () => {
              const picked = await nativePickFiles('Select Video', ['Video Files (*.mkv;*.mp4;*.avi;*.mov;*.m4v)'])
              if (picked[0]) setVideoPath(picked[0])
            }}
            className="h-10 w-10 inline-flex items-center justify-center rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] cursor-pointer"
          >
            <FolderOpen className="w-4 h-4" />
          </button>
        </div>
        <div className="flex gap-2 flex-wrap">
          {currentMovie && (
            <button
              type="button"
              onClick={() => setVideoPath(currentMovie)}
              className="h-7 px-2.5 inline-flex items-center gap-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-[11px] font-medium hover:bg-[var(--bg-hover)] cursor-pointer"
            >
              <Film className="w-3 h-3" /> Use Current: {basename(currentMovie)}
            </button>
          )}
          {latestOutputFile && (
            <button
              type="button"
              onClick={() => setVideoPath(latestOutputFile)}
              className="h-7 px-2.5 inline-flex items-center gap-1 rounded-lg bg-[var(--accent)]/15 text-[var(--accent)] text-[11px] font-medium hover:bg-[var(--accent)]/25 cursor-pointer"
            >
              <Sparkles className="w-3 h-3" /> Use Clean Movie
            </button>
          )}
        </div>
      </div>

      <div className="space-y-2 pt-2 border-t border-[var(--border-subtle)]">
        <span className="text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider">Pacing Style</span>
        <div className="grid grid-cols-1 gap-2">
          {STYLE_OPTIONS.map((opt) => {
            const active = style === opt.id
            return (
              <button
                key={opt.id}
                type="button"
                aria-pressed={active}
                onClick={() => setStyle(opt.id)}
                className={`w-full text-left px-3 py-2 rounded-xl border transition cursor-pointer ${
                  active
                    ? 'border-[var(--accent)] bg-[var(--accent)]/12 text-white'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)]'
                }`}
              >
                <div className="text-xs font-semibold">{opt.label}</div>
                <div className="text-[11px] text-[var(--text-muted)]">{opt.desc}</div>
              </button>
            )
          })}
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3 pt-2 border-t border-[var(--border-subtle)]">
        <div className="space-y-1.5 col-span-2">
          <span className="text-xs text-[var(--text-muted)]">Target Length</span>
          <div className="grid grid-cols-4 gap-2">
            {LENGTH_OPTIONS.map((sec) => (
              <button
                key={sec}
                type="button"
                aria-pressed={targetDuration === sec}
                onClick={() => setTargetDuration(sec)}
                className={`h-8 rounded-lg border text-xs font-semibold tabular-nums cursor-pointer ${
                  targetDuration === sec
                    ? 'border-[var(--accent)] bg-[var(--accent)] text-white'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
                }`}
              >
                {sec}s
              </button>
            ))}
          </div>
        </div>

        <label htmlFor="trailer-title-input" className="space-y-1 text-xs">
          <span className="text-[var(--text-muted)]">Title Card Text</span>
          <input
            id="trailer-title-input"
            type="text"
            value={titleText}
            onChange={(e) => setTitleText(e.target.value)}
            placeholder="Auto from filename"
            className="w-full h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 text-xs"
          />
        </label>

        <label htmlFor="trailer-tagline-input" className="space-y-1 text-xs">
          <span className="text-[var(--text-muted)]">Tagline</span>
          <input
            id="trailer-tagline-input"
            type="text"
            value={taglineText}
            onChange={(e) => setTaglineText(e.target.value)}
            placeholder="COMING SOON"
            className="w-full h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 text-xs"
          />
        </label>
      </div>

      <div className="space-y-2.5 pt-2 border-t border-[var(--border-subtle)]">
        <Toggle
          checked={spoilerSafe}
          onChange={setSpoilerSafe}
          label="Spoiler-Safe Guard"
          description="Skips the final 15% of the movie when picking clips"
        />
        <Toggle
          checked={includeTitleCards}
          onChange={setIncludeTitleCards}
          label="Fade-to-Black Title Cards"
          description="Adds mid-trailer tagline and closing movie title card"
        />
        <Toggle
          checked={sfxEnabled}
          onChange={setSfxEnabled}
          label="Synthesized Cinematic SFX (0 MB)"
          description="Sub-bass booms, tension risers, and montage whooshes"
        />
      </div>

      <div className="space-y-2 pt-2 border-t border-[var(--border-subtle)] text-xs">
        <div className="flex items-center justify-between">
          <label htmlFor="trailer-music-input" className="text-[var(--text-muted)] inline-flex items-center gap-1.5">
            <Music className="w-3.5 h-3.5" /> Background Music (Optional)
          </label>
          {musicPath && (
            <button
              type="button"
              onClick={() => setMusicPath('')}
              aria-label="Clear background music file"
              className="inline-flex items-center gap-1 text-[11px] text-[var(--danger)] hover:underline cursor-pointer"
            >
              <X className="w-3 h-3" /> Clear
            </button>
          )}
        </div>
        <div className="flex gap-2">
          <input
            id="trailer-music-input"
            type="text"
            value={musicPath}
            onChange={(e) => setMusicPath(e.target.value)}
            placeholder="Auto-ducked under dialogue (.mp3 / .wav / .flac)"
            className="flex-1 h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 text-xs"
          />
          <button
            type="button"
            aria-label="Browse for background music file"
            onClick={async () => {
              const picked = await nativePickFiles('Select Music Bed', ['Audio Files (*.mp3;*.wav;*.flac;*.m4a)'])
              if (picked[0]) setMusicPath(picked[0])
            }}
            className="h-9 w-9 inline-flex items-center justify-center rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] cursor-pointer"
          >
            <FolderOpen className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="grid grid-cols-2 gap-3 pt-1">
          <label htmlFor="trailer-music-vol" className="space-y-1">
            <span className="text-[var(--text-muted)] flex justify-between">
              <span>Music Level</span>
              <span className="tabular-nums">{Math.round(musicVolume * 100)}%</span>
            </span>
            <input
              id="trailer-music-vol"
              type="range"
              min={0.05}
              max={1}
              step={0.05}
              value={musicVolume}
              disabled={!musicPath}
              onChange={(e) => setMusicVolume(Number(e.target.value))}
              className="w-full accent-[var(--accent)] disabled:opacity-40"
            />
          </label>
          <label htmlFor="trailer-format-select" className="space-y-1">
            <span className="text-[var(--text-muted)]">Output Format</span>
            <select
              id="trailer-format-select"
              value={outputFormat}
              onChange={(e) => setOutputFormat(e.target.value as 'mp4' | 'mkv')}
              className="w-full h-8 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2 text-xs"
            >
              <option value="mp4">MP4 (faststart, best sharing)</option>
              <option value="mkv">MKV (Matroska)</option>
            </select>
          </label>
        </div>
      </div>

      <div className="flex gap-2.5 pt-1">
        {isBusyTrailer ? (
          <button
            type="button"
            onClick={onCancel}
            className="flex-1 h-10 inline-flex items-center justify-center gap-2 rounded-xl bg-[var(--danger)] text-white text-sm font-semibold cursor-pointer"
          >
            <Square className="w-3.5 h-3.5 fill-current" /> Cancel
          </button>
        ) : (
          <button
            type="button"
            disabled={job.busy || !videoPath}
            onClick={onGenerate}
            className="flex-1 h-10 inline-flex items-center justify-center gap-2 rounded-xl bg-[var(--accent)] text-white text-sm font-semibold hover:bg-[var(--accent-hover)] disabled:opacity-40 cursor-pointer"
          >
            <Clapperboard className="w-4 h-4" /> Generate Storyboard
          </button>
        )}
      </div>

      {isBusyTrailer && (
        <div className="space-y-1.5" role="status" aria-live="polite">
          <div className="h-2 rounded-full bg-[var(--bg-elevated)] overflow-hidden">
            <div className="h-full bg-[var(--accent)] transition-[width] duration-200" style={{ width: `${Math.max(4, job.progress)}%` }} />
          </div>
          <div className="text-xs text-[var(--text-muted)] flex justify-between gap-2">
            <span className="truncate">{job.status_text}</span>
            <span className="tabular-nums shrink-0">{job.progress}%</span>
          </div>
        </div>
      )}
    </div>
  )
}
