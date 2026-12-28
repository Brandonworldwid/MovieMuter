import { Download, Film, FolderOpen, ScanEye, Sparkles, Square } from 'lucide-react'
import { basename, nativePickFiles } from '../lib/api'
import type { JobState } from '../lib/types'
import { Toggle } from './Toggle'

interface SceneGuardControlsProps {
  videoPath: string
  setVideoPath: (p: string) => void
  currentMovie: string
  latestOutputFile: string
  detectNudity: boolean
  setDetectNudity: (v: boolean) => void
  detectViolence: boolean
  setDetectViolence: (v: boolean) => void
  detectStrobe: boolean
  setDetectStrobe: (v: boolean) => void
  nudityModel: 'nudenet_320n' | 'nudenet_640m'
  setNudityModel: (m: 'nudenet_320n' | 'nudenet_640m') => void
  sensitivity: 'strict' | 'balanced' | 'mild'
  setSensitivity: (s: 'strict' | 'balanced' | 'mild') => void
  defaultAction: string
  setDefaultAction: (a: string) => void
  has320: boolean
  has640: boolean
  hasVit: boolean
  job: JobState
  isBusyGuard: boolean
  onDownloadModel: (id: string) => void
  onStartScan: () => void
  onCancel: () => void
}

export function SceneGuardControls(props: SceneGuardControlsProps) {
  const {
    videoPath, setVideoPath, currentMovie, latestOutputFile,
    detectNudity, setDetectNudity, detectViolence, setDetectViolence,
    detectStrobe, setDetectStrobe, nudityModel, setNudityModel,
    sensitivity, setSensitivity, defaultAction, setDefaultAction,
    has320, has640, hasVit, job, isBusyGuard,
    onDownloadModel, onStartScan, onCancel,
  } = props

  return (
    <div className="lg:col-span-5 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
      <div className="space-y-2">
        <span className="text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider">Target Video</span>
        <div className="flex gap-2">
          <input
            type="text"
            value={videoPath}
            onChange={(e) => setVideoPath(e.target.value)}
            placeholder="Select a movie or video file..."
            aria-label="Target video file path"
            className="flex-1 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm"
          />
          <button
            type="button"
            aria-label="Browse for video file"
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
            <button type="button" onClick={() => setVideoPath(currentMovie)} className="h-7 px-2.5 inline-flex items-center gap-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-[11px] font-medium hover:bg-[var(--bg-hover)] cursor-pointer">
              <Film className="w-3 h-3" /> Use Current: {basename(currentMovie)}
            </button>
          )}
          {latestOutputFile && (
            <button type="button" onClick={() => setVideoPath(latestOutputFile)} className="h-7 px-2.5 inline-flex items-center gap-1 rounded-lg bg-[var(--accent)]/15 text-[var(--accent)] text-[11px] font-medium hover:bg-[var(--accent)]/25 cursor-pointer">
              <Sparkles className="w-3 h-3" /> Use Clean Movie
            </button>
          )}
        </div>
      </div>

      <div className="space-y-2.5 pt-2 border-t border-[var(--border-subtle)]">
        <Toggle checked={detectNudity} onChange={setDetectNudity} label="Nudity / Explicit (NudeNet ONNX)" description="Bounding-box detection for Smart Region Blur" />
        <Toggle checked={detectViolence} onChange={setDetectViolence} label="Violence & Gore (ViT INT8 ONNX)" description="Flags graphic fights and intense violent scenes" />
        <Toggle checked={detectStrobe} onChange={setDetectStrobe} label="Flashing / Strobe Lights (0 MB)" description="Deterministic WCAG 2.3.1 photosensitive flash scan" />
      </div>

      <div className="grid grid-cols-2 gap-3 text-xs pt-2 border-t border-[var(--border-subtle)]">
        <label className="space-y-1">
          <span className="text-[var(--text-muted)]">Sensitivity</span>
          <select value={sensitivity} onChange={(e) => setSensitivity(e.target.value as 'strict' | 'balanced' | 'mild')} className="w-full h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5">
            <option value="strict">Strict</option>
            <option value="balanced">Balanced</option>
            <option value="mild">Mild</option>
          </select>
        </label>
        <label className="space-y-1">
          <span className="text-[var(--text-muted)]">Nudity Model</span>
          <select value={nudityModel} onChange={(e) => setNudityModel(e.target.value as 'nudenet_320n' | 'nudenet_640m')} className="w-full h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5">
            <option value="nudenet_320n">320n Fast (12 MB)</option>
            <option value="nudenet_640m">640m Precision (103 MB)</option>
          </select>
        </label>
        <label className="space-y-1 col-span-2">
          <span className="text-[var(--text-muted)]">Default Scene Action</span>
          <select value={defaultAction} onChange={(e) => setDefaultAction(e.target.value)} className="w-full h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5">
            <option value="auto">Auto (Smart Box Blur for nudity, Full Blur otherwise)</option>
            <option value="full_blur">Full-Frame Blur</option>
            <option value="blackout">Blackout + Mute Audio</option>
            <option value="cut">Cut / Skip Scene</option>
            <option value="edl_chapter">EDL / Chapter Skip Only (0 re-encode)</option>
          </select>
        </label>
      </div>

      {((detectNudity && !has320 && !has640) || (detectViolence && !hasVit)) && (
        <div className="rounded-xl border border-[var(--warning)]/35 bg-[var(--warning)]/10 p-3 space-y-2 text-xs">
          <div className="font-semibold text-[var(--warning)]">Missing optional vision model(s)</div>
          <div className="flex flex-wrap gap-2">
            {detectNudity && !has320 && !has640 && (
              <button type="button" disabled={job.busy} onClick={() => onDownloadModel(nudityModel)} className="h-7 px-2.5 inline-flex items-center gap-1 rounded-lg bg-[var(--accent)] text-white font-semibold disabled:opacity-40 cursor-pointer">
                <Download className="w-3 h-3" /> Download {nudityModel}
              </button>
            )}
            {detectViolence && !hasVit && (
              <button type="button" disabled={job.busy} onClick={() => onDownloadModel('vit_violence_int8')} className="h-7 px-2.5 inline-flex items-center gap-1 rounded-lg bg-[var(--accent)] text-white font-semibold disabled:opacity-40 cursor-pointer">
                <Download className="w-3 h-3" /> Download ViT Violence (87 MB)
              </button>
            )}
          </div>
        </div>
      )}

      {nudityModel === 'nudenet_640m' && !has640 && has320 && detectNudity && (
        <p className="text-[11px] text-[var(--text-muted)]">640m isn&apos;t cached yet — scan will fall back to cached 320n until downloaded.</p>
      )}

      <div className="flex gap-2.5">
        {isBusyGuard ? (
          <button type="button" onClick={onCancel} className="flex-1 h-10 inline-flex items-center justify-center gap-2 rounded-xl bg-[var(--danger)] text-white text-sm font-semibold cursor-pointer">
            <Square className="w-3.5 h-3.5 fill-current" /> Cancel
          </button>
        ) : (
          <button type="button" disabled={job.busy || !videoPath} onClick={onStartScan} className="flex-1 h-10 inline-flex items-center justify-center gap-2 rounded-xl bg-[var(--accent)] text-white text-sm font-semibold hover:bg-[var(--accent-hover)] disabled:opacity-40 cursor-pointer">
            <ScanEye className="w-4 h-4" /> Scan Video
          </button>
        )}
      </div>

      {isBusyGuard && (
        <div className="space-y-1.5">
          <div className="h-2 rounded-full bg-[var(--bg-elevated)] overflow-hidden">
            <div className="h-full bg-[var(--accent)] transition-[width] duration-200" style={{ width: `${Math.max(4, job.progress)}%` }} />
          </div>
          <div className="text-xs text-[var(--text-muted)] flex justify-between">
            <span className="truncate">{job.status_text}</span>
            <span className="tabular-nums">{job.progress}%</span>
          </div>
        </div>
      )}
    </div>
  )
}
