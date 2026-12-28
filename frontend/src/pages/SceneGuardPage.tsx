import { useCallback, useEffect, useMemo, useState } from 'react'
import { ShieldAlert } from 'lucide-react'
import { PageHeader } from '../components/PageHeader'
import { SceneGuardControls } from '../components/SceneGuardControls'
import { SceneReviewCard } from '../components/SceneReviewCard'
import { api, nativeReveal } from '../lib/api'
import type {
  HealthInfo,
  JobState,
  RuntimeStatus,
  SceneGuardAction,
  SceneGuardScanResult,
  SceneGuardScene,
} from '../lib/types'

interface SceneGuardPageProps {
  currentMovie: string
  latestOutputFile: string
  health: HealthInfo | null
  runtime: RuntimeStatus | null
  job: JobState
  onCancel: () => void
  onOpenSettings: () => void
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void
}

type CatFilter = 'all' | 'nudity' | 'violence' | 'strobe'

export function SceneGuardPage({
  currentMovie,
  latestOutputFile,
  health,
  runtime,
  job,
  onCancel,
  onOpenSettings,
  onToast,
}: SceneGuardPageProps) {
  const [videoPath, setVideoPath] = useState(currentMovie || '')
  const [detectNudity, setDetectNudity] = useState(true)
  const [detectViolence, setDetectViolence] = useState(true)
  const [detectStrobe, setDetectStrobe] = useState(true)
  const [nudityModel, setNudityModel] = useState<'nudenet_320n' | 'nudenet_640m'>('nudenet_320n')
  const [sensitivity, setSensitivity] = useState<'strict' | 'balanced' | 'mild'>('balanced')
  const [defaultAction, setDefaultAction] = useState<string>('auto')
  const [exportEdl, setExportEdl] = useState(true)
  const [shiftSubs, setShiftSubs] = useState(true)
  const [scanResult, setScanResult] = useState<SceneGuardScanResult | null>(null)
  const [scenes, setScenes] = useState<SceneGuardScene[]>([])
  const [catFilter, setCatFilter] = useState<CatFilter>('all')
  const [bulkAction, setBulkAction] = useState<SceneGuardAction>('full_blur')
  const [loadingCache, setLoadingCache] = useState(false)
  const [errorMsg, setErrorMsg] = useState('')
  const [dirty, setDirty] = useState(false)

  const sgStatus = runtime?.scene_guard || health?.scene_guard
  const has320 = Boolean(sgStatus?.models?.nudenet_320n?.available)
  const has640 = Boolean(sgStatus?.models?.nudenet_640m?.available)
  const hasVit = Boolean(sgStatus?.models?.vit_violence_int8?.available)

  const loadCache = useCallback(async (path: string) => {
    if (!path) return
    setLoadingCache(true)
    setErrorMsg('')
    try {
      const res = await api.get<{ found: boolean; scan: SceneGuardScanResult | null }>(
        `/api/scene-guard/scan-cache?path=${encodeURIComponent(path)}`
      )
      if (res.found && res.scan) {
        setScanResult(res.scan)
        setScenes(res.scan.scenes || [])
        setDirty(false)
      } else {
        setScanResult(null)
        setScenes([])
      }
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : 'Could not load scan cache.')
    } finally {
      setLoadingCache(false)
    }
  }, [])

  useEffect(() => {
    if (videoPath) loadCache(videoPath)
  }, [videoPath, loadCache])

  useEffect(() => {
    if (job.scene_guard_result && job.scene_guard_result.video_path === videoPath) {
      setScanResult(job.scene_guard_result)
      setScenes(job.scene_guard_result.scenes || [])
      setDirty(false)
    }
  }, [job.scene_guard_result, videoPath])

  const filteredScenes = useMemo(
    () => (catFilter === 'all' ? scenes : scenes.filter((s) => s.category === catFilter)),
    [scenes, catFilter]
  )
  const activeCount = useMemo(() => scenes.filter((s) => s.action !== 'dismiss').length, [scenes])
  const isBusyGuard =
    job.busy && (job.job_type === 'scene_guard_scan' || job.job_type === 'scene_guard_apply')

  const startScan = async () => {
    if (!videoPath) return onToast('Pick a video file first.', 'info')
    if (!detectNudity && !detectViolence && !detectStrobe) {
      return onToast('Enable at least one detection category.', 'info')
    }
    setErrorMsg('')
    try {
      await api.post('/api/scene-guard/scan', {
        video_path: videoPath,
        detect_nudity: detectNudity,
        detect_violence: detectViolence,
        detect_strobe: detectStrobe,
        nudity_model: nudityModel,
        sensitivity,
        sample_fps: 1.0,
        default_action: defaultAction,
      })
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Scan failed to start.'
      setErrorMsg(msg)
      onToast(msg, 'error')
    }
  }

  const applyActions = async () => {
    if (!videoPath || activeCount === 0) return
    setErrorMsg('')
    try {
      await api.post('/api/scene-guard/apply', {
        video_path: videoPath,
        scenes,
        export_edl: exportEdl,
        shift_subtitles: shiftSubs,
      })
      setDirty(false)
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Apply failed to start.'
      setErrorMsg(msg)
      onToast(msg, 'error')
    }
  }

  const downloadModel = (modelId: string) => {
    api
      .post('/api/models/download', { model_id: modelId })
      .then(() => onToast(`Downloading ${modelId}...`, 'info'))
      .catch((e: unknown) => onToast(e instanceof Error ? e.message : 'Download failed', 'error'))
  }

  const updateScene = (id: string, patch: Partial<SceneGuardScene>) => {
    setScenes((prev) => prev.map((s) => (s.id === id ? { ...s, ...patch } : s)))
    setDirty(true)
  }

  const applyBulk = () => {
    setScenes((prev) =>
      prev.map((s) => {
        if (catFilter !== 'all' && s.category !== catFilter) return s
        const nextAct = bulkAction === 'box_blur' && !s.boxes?.length ? 'full_blur' : bulkAction
        return { ...s, action: nextAct, mute_audio: nextAct === 'blackout' ? true : s.mute_audio }
      })
    )
    setDirty(true)
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-[1440px] mx-auto w-full flex flex-col gap-5 p-6">
        <PageHeader
          title="Visual Scene Guard"
          subtitle="Offline nudity, violence/gore, and photosensitive strobe scanner with privacy-blurred review"
          actions={
            <button
              type="button"
              onClick={onOpenSettings}
              className="h-9 px-3.5 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-xs font-semibold hover:bg-[var(--bg-hover)] cursor-pointer"
            >
              Manage Vision Models
            </button>
          }
        />

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          <SceneGuardControls
            videoPath={videoPath}
            setVideoPath={setVideoPath}
            currentMovie={currentMovie}
            latestOutputFile={latestOutputFile}
            detectNudity={detectNudity}
            setDetectNudity={setDetectNudity}
            detectViolence={detectViolence}
            setDetectViolence={setDetectViolence}
            detectStrobe={detectStrobe}
            setDetectStrobe={setDetectStrobe}
            nudityModel={nudityModel}
            setNudityModel={setNudityModel}
            sensitivity={sensitivity}
            setSensitivity={setSensitivity}
            defaultAction={defaultAction}
            setDefaultAction={setDefaultAction}
            has320={has320}
            has640={has640}
            hasVit={hasVit}
            job={job}
            isBusyGuard={isBusyGuard}
            onDownloadModel={downloadModel}
            onStartScan={startScan}
            onCancel={onCancel}
          />

          <div className="lg:col-span-7 space-y-4">
            {errorMsg && (
              <div className="rounded-xl border border-[var(--danger)]/40 bg-[var(--danger)]/10 px-4 py-3 text-xs text-[var(--danger)]">{errorMsg}</div>
            )}
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 flex items-center justify-between gap-3 flex-wrap">
              <div className="flex items-center gap-1.5 flex-wrap">
                {(['all', 'nudity', 'violence', 'strobe'] as const).map((c) => (
                  <button
                    key={c}
                    type="button"
                    onClick={() => setCatFilter(c)}
                    className={`h-8 px-3 rounded-lg text-xs font-semibold capitalize transition-colors cursor-pointer ${
                      catFilter === c ? 'bg-[var(--accent)] text-white' : 'bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-white'
                    }`}
                  >
                    {c} ({c === 'all' ? scenes.length : scenes.filter((s) => s.category === c).length})
                  </button>
                ))}
              </div>
              {scenes.length > 0 && (
                <div className="flex items-center gap-2 text-xs">
                  <select aria-label="Bulk scene action" value={bulkAction} onChange={(e) => setBulkAction(e.target.value as SceneGuardAction)} className="h-8 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2">
                    <option value="box_blur">Box Blur</option>
                    <option value="full_blur">Full Blur</option>
                    <option value="blackout">Blackout</option>
                    <option value="cut">Cut / Skip</option>
                    <option value="edl_chapter">EDL / Chapter</option>
                    <option value="dismiss">Dismiss</option>
                  </select>
                  <button type="button" onClick={applyBulk} className="h-8 px-2.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] font-semibold hover:bg-[var(--bg-hover)] cursor-pointer">
                    Set Visible
                  </button>
                </div>
              )}
            </div>

            {loadingCache ? (
              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-10 text-center text-sm text-[var(--text-muted)]">Checking cached scan...</div>
            ) : filteredScenes.length === 0 ? (
              <div className="rounded-2xl border border-dashed border-[var(--border-subtle)] bg-[var(--bg-surface)]/50 p-10 text-center space-y-2">
                <ShieldAlert className="w-8 h-8 mx-auto text-[var(--text-muted)]" />
                <p className="text-sm text-[var(--text-secondary)]">
                  {scanResult ? 'No flagged scenes match this filter.' : 'Select a video and run Scan Video to detect scenes.'}
                </p>
              </div>
            ) : (
              <div className="space-y-3">
                {filteredScenes.map((sc) => (
                  <SceneReviewCard
                    key={sc.id}
                    scene={sc}
                    onChangeAction={(id, action) => updateScene(id, { action, mute_audio: action === 'blackout' ? true : sc.mute_audio })}
                    onToggleMute={(id, mute_audio) => updateScene(id, { mute_audio })}
                  />
                ))}
              </div>
            )}

            {scenes.length > 0 && (
              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 flex items-center justify-between gap-3 flex-wrap">
                <div className="flex items-center gap-4 text-xs">
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input type="checkbox" checked={exportEdl} onChange={(e) => setExportEdl(e.target.checked)} className="accent-[var(--accent)]" />
                    Export .EDL
                  </label>
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input type="checkbox" checked={shiftSubs} onChange={(e) => setShiftSubs(e.target.checked)} className="accent-[var(--accent)]" />
                    Shift sidecar .srt on cuts
                  </label>
                  {dirty && <span className="text-[var(--warning)] font-medium">Unsaved edits</span>}
                </div>
                <div className="flex items-center gap-2">
                  {job.output_file && (
                    <button type="button" onClick={() => nativeReveal(job.output_file)} className="h-9 px-3 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-xs font-semibold hover:bg-[var(--bg-hover)] cursor-pointer">
                      Reveal Output
                    </button>
                  )}
                  <button type="button" disabled={job.busy || activeCount === 0} onClick={applyActions} className="h-9 px-4 rounded-xl bg-[var(--success)] text-black text-xs font-semibold hover:brightness-110 disabled:opacity-40 cursor-pointer">
                    Apply to {activeCount} Scene(s)
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
