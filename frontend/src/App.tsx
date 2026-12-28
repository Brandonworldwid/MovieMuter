import { useCallback, useEffect, useState } from 'react'
import {
  AudioWaveform,
  Captions,
  Clapperboard,
  FolderEdit,
  Languages,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Wifi,
  WifiOff,
} from 'lucide-react'
import { FirstRunWizard } from './components/FirstRunWizard'
import { LogDrawer } from './components/LogDrawer'
import { UpdateModal } from './components/UpdateModal'
import { api, basename, connectEvents } from './lib/api'
import type {
  HealthInfo,
  JobState,
  MediaProbe,
  MuteHit,
  RuntimeStatus,
  SettingsMap,
  UpdateInfo,
} from './lib/types'
import { DubbingPage } from './pages/DubbingPage'
import { MuterPage } from './pages/MuterPage'
import { RenamerPage } from './pages/RenamerPage'
import { SceneGuardPage } from './pages/SceneGuardPage'
import { SettingsPage } from './pages/SettingsPage'
import { SubtitlesPage } from './pages/SubtitlesPage'
import { TrailerPage } from './pages/TrailerPage'
import { VerifyStudioPage } from './pages/VerifyStudioPage'

type NavPage = 'muter' | 'verify' | 'sceneguard' | 'trailer' | 'subtitles' | 'dubbing' | 'renamer' | 'settings'

interface ToastItem {
  id: number
  msg: string
  kind: 'info' | 'success' | 'error'
}

const EMPTY_JOB: JobState = {
  busy: false,
  job_type: 'idle',
  current_movie: '',
  progress: 0,
  step: 0,
  status_text: 'Ready',
  eta_label: '',
  word_counts: {},
  detected_mutes: [],
  output_file: '',
  prompt_redo: 0,
  batch_index: 0,
  batch_total: 0,
  last_error: '',
  model_download: null,
  benchmark_result: null,
  dubbing_preview_wav: '',
  scene_guard_result: null,
  trailer_result: null,
  logs: [],
  watch_pending: 0,
}

export default function App() {
  const [page, setPage] = useState<NavPage>('muter')
  const [connected, setConnected] = useState(false)
  const [health, setHealth] = useState<HealthInfo | null>(null)
  const [settings, setSettings] = useState<SettingsMap | null>(null)
  const [presets, setPresets] = useState<Record<string, string[]>>({})
  const [runtime, setRuntime] = useState<RuntimeStatus | null>(null)
  const [job, setJob] = useState<JobState>(EMPTY_JOB)
  const [logOpen, setLogOpen] = useState(false)

  // Muter workspace state
  const [media, setMedia] = useState<MediaProbe | null>(null)
  const [queue, setQueue] = useState<string[]>([])
  const [selectedTrack, setSelectedTrack] = useState(0)
  const [activePreset, setActivePreset] = useState('Clean')
  const [selectedWords, setSelectedWords] = useState<string[]>([])
  const [versionTracks, setVersionTracks] = useState<string[]>([])

  // Updates & wizard
  const [updateInfo, setUpdateInfo] = useState<UpdateInfo | null>(null)
  const [installerPath, setInstallerPath] = useState('')
  const [toasts, setToasts] = useState<ToastItem[]>([])

  const toast = useCallback((msg: string, kind: 'info' | 'success' | 'error' = 'info') => {
    const id = Date.now() + Math.random()
    setToasts((prev) => [...prev.slice(-3), { id, msg, kind }])
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id))
    }, 4200)
  }, [])

  const loadBootstrap = useCallback(async () => {
    try {
      const [h, s, rt] = await Promise.all([
        api.get<HealthInfo>('/api/health'),
        api.get<{ settings: SettingsMap; presets: Record<string, string[]> }>('/api/settings'),
        api.get<RuntimeStatus>('/api/runtime/status'),
      ])
      setHealth(h)
      setSettings(s.settings)
      setPresets(s.presets)
      setRuntime(rt)
      document.documentElement.setAttribute('data-theme', s.settings.theme || 'dark_gray')
      setSelectedWords(s.presets['Clean'] || s.settings.clean_words || [])
    } catch (err: any) {
      toast(`Backend init error: ${err.message}`, 'error')
    }
  }, [toast])

  useEffect(() => {
    loadBootstrap()
  }, [loadBootstrap])

  // Apply live theme changes
  useEffect(() => {
    if (settings?.theme) {
      document.documentElement.setAttribute('data-theme', settings.theme)
    }
  }, [settings?.theme])

  // Connect live WebSocket events
  useEffect(() => {
    return connectEvents(
      (evt) => {
        if (!evt?.type) return
        if (evt.type === 'snapshot') {
          setJob(evt as JobState)
        } else if (evt.type === 'log') {
          setJob((prev) => ({ ...prev, logs: [...prev.logs.slice(-399), evt.line] }))
        } else if (evt.type === 'progress') {
          setJob((prev) => ({ ...prev, progress: evt.progress, eta_label: evt.eta_label ?? prev.eta_label }))
        } else if (evt.type === 'eta') {
          setJob((prev) => ({ ...prev, eta_label: evt.eta_label || '' }))
        } else if (evt.type === 'step') {
          setJob((prev) => ({ ...prev, step: evt.step, eta_label: evt.eta_label ?? prev.eta_label }))
        } else if (evt.type === 'status') {
          setJob((prev) => ({ ...prev, status_text: evt.status_text || prev.status_text }))
        } else if (evt.type === 'model_download') {
          setJob((prev) => ({
            ...prev,
            model_download: evt.data,
            progress: evt.progress ?? prev.progress,
            eta_label: evt.eta_label ?? prev.eta_label,
          }))
        } else if (evt.type === 'benchmark_result') {
          setJob((prev) => ({ ...prev, benchmark_result: evt.result }))
        } else if (evt.type === 'counts') {
          setJob((prev) => ({ ...prev, word_counts: evt.word_counts || {} }))
        } else if (evt.type === 'mutes_reset') {
          setJob((prev) => ({ ...prev, detected_mutes: [] }))
        } else if (evt.type === 'mute_hit') {
          setJob((prev) => ({ ...prev, detected_mutes: [...prev.detected_mutes, evt.item] }))
        } else if (evt.type === 'batch_file') {
          setJob((prev) => ({
            ...prev,
            batch_index: evt.index,
            batch_total: evt.total,
            current_movie: evt.movie,
            status_text: `Processing ${basename(evt.movie)} (${evt.index}/${evt.total})...`,
          }))
        } else if (evt.type === 'job_start') {
          setJob((prev) => ({
            ...prev,
            busy: true,
            job_type: evt.job_type,
            current_movie: evt.movie || '',
            progress: 0,
            step: 0,
            status_text: evt.status_text || 'Working...',
            eta_label: '',
            ...(evt.job_type === 'analyze' ? { word_counts: {}, detected_mutes: [], output_file: '' } : {}),
            ...(evt.job_type === 'mute' ? { detected_mutes: [], output_file: '' } : {}),
            ...(evt.job_type === 'dubbing_preview' ? { dubbing_preview_wav: '' } : {}),
          }))
        } else if (evt.type === 'job_done') {
          setJob((prev) => ({
            ...prev,
            busy: false,
            job_type: 'idle',
            progress: evt.ok ? 100 : prev.progress,
            status_text: evt.message || (evt.ok ? 'Done' : 'Stopped'),
            eta_label: '',
            model_download: null,
            output_file: evt.output_file || prev.output_file,
            dubbing_preview_wav: evt.dubbing_preview_wav ?? prev.dubbing_preview_wav,
            scene_guard_result: evt.scene_guard_result ?? prev.scene_guard_result,
            trailer_result: evt.trailer_result ?? prev.trailer_result,
            word_counts: evt.word_counts || prev.word_counts,
            detected_mutes: evt.detected_mutes || prev.detected_mutes,
            benchmark_result: evt.benchmark_result || prev.benchmark_result,
          }))
          if (evt.installer_path) setInstallerPath(evt.installer_path)
          if (
            evt.job_type === 'cuda_install' ||
            evt.job_type === 'htdemucs_install' ||
            evt.job_type === 'dubbing_install' ||
            evt.job_type === 'model_download'
          ) {
            api
              .get<RuntimeStatus>('/api/runtime/status?refresh=true')
              .then(setRuntime)
              .catch((err) => console.warn('Failed to refresh runtime status:', err))
            api
              .get<HealthInfo>('/api/health')
              .then(setHealth)
              .catch((err) => console.warn('Failed to refresh health status:', err))
          }
          if (evt.ok && evt.job_type === 'analyze' && evt.current_movie) {
            api
              .post<MediaProbe>('/api/media/probe', { path: evt.current_movie })
              .then((info) => {
                setMedia((cur) => (cur && cur.path === info.path ? info : cur))
              })
              .catch((err) => console.warn('Failed to re-probe analyzed movie:', err))
          }
          toast(evt.message || (evt.ok ? 'Job complete!' : 'Job stopped.'), evt.ok ? 'success' : 'error')
        } else if (evt.type === 'prompt_redo') {
          toast(`Verification spotted ${evt.count} potential leak(s) — check Verify Studio.`, 'info')
        }
      },
      (isUp) => setConnected(isUp)
    )
  }, [toast])

  // Load a movie & probe tracks/cache
  const loadMovie = async (path: string) => {
    try {
      const info = await api.post<MediaProbe>('/api/media/probe', { path })
      setMedia(info)
      setSelectedTrack(info.recommended_track ?? 0)
      if (info.has_cached_transcript && Object.keys(info.cached_word_counts).length > 0) {
        setJob((prev) => ({ ...prev, word_counts: info.cached_word_counts }))
      }
      toast(`Loaded ${info.clean_title || info.filename}`, 'info')
    } catch (err: any) {
      toast(err.message, 'error')
    }
  }

  const scanFolder = async (folder: string) => {
    try {
      const res = await api.post<{ files: string[] }>('/api/media/scan', { folder })
      if (!res.files.length) return toast('No uncleaned videos found in that folder.', 'info')
      if (!media) {
        await loadMovie(res.files[0])
        if (res.files.length > 1) setQueue((p) => Array.from(new Set([...p, ...res.files.slice(1)])))
      } else {
        setQueue((p) => Array.from(new Set([...p, ...res.files])))
      }
      toast(`Added ${res.files.length} video(s) from folder.`, 'success')
    } catch (err: any) {
      toast(err.message, 'error')
    }
  }

  const updateSettings = async (updates: Partial<SettingsMap>) => {
    const res = await api.put<{ settings: SettingsMap }>('/api/settings', { updates })
    setSettings(res.settings)
    const full = await api.get<{ settings: SettingsMap; presets: Record<string, string[]> }>('/api/settings')
    setPresets(full.presets)
  }

  const selectPreset = (name: string) => {
    setActivePreset(name)
    if (name !== 'Custom' && presets[name]) {
      setSelectedWords([...presets[name]])
    }
  }

  const toggleWord = (word: string) => {
    setActivePreset('Custom')
    setSelectedWords((prev) => (prev.includes(word) ? prev.filter((w) => w !== word) : [...prev, word]))
  }

  const savePreset = async (name: string, words: string[]) => {
    try {
      await api.post('/api/settings/presets', { name, words })
      const full = await api.get<{ settings: SettingsMap; presets: Record<string, string[]> }>('/api/settings')
      setPresets(full.presets)
      setSettings(full.settings)
      setActivePreset(name)
      toast(`Saved preset "${name}".`, 'success')
    } catch (err: any) {
      toast(err.message, 'error')
    }
  }

  const deletePreset = async (name: string) => {
    try {
      await api.del(`/api/settings/presets/${encodeURIComponent(name)}`)
      const full = await api.get<{ settings: SettingsMap; presets: Record<string, string[]> }>('/api/settings')
      setPresets(full.presets)
      setSettings(full.settings)
      toast(`Deleted preset "${name}".`, 'info')
    } catch (err: any) {
      toast(err.message, 'error')
    }
  }

  const startAnalyze = async (force = false) => {
    if (!media) return
    setLogOpen(true)
    try {
      await api.post('/api/jobs/analyze', {
        movies: [media.path, ...queue],
        audio_track_index: selectedTrack,
        whisper_model: settings?.whisper_model,
        force_reanalyze: force,
        express_mode: settings?.subtitle_express_mode,
        sniper_mode: settings?.turbo_sniper_mode,
      })
    } catch (err: any) {
      toast(err.message, 'error')
    }
  }

  const startMute = async () => {
    if (!media) return
    setLogOpen(true)
    try {
      const vtPayload = versionTracks.map((name) => ({ name, words: presets[name] || [] }))
      await api.post('/api/jobs/mute', {
        movie: media.path,
        audio_track_index: selectedTrack,
        whisper_model: settings?.whisper_model,
        words: selectedWords,
        edition: activePreset === 'Custom' ? null : activePreset,
        version_tracks: vtPayload.length > 0 ? vtPayload : null,
        express_mode: settings?.subtitle_express_mode,
        sniper_mode: settings?.turbo_sniper_mode,
      })
    } catch (err: any) {
      toast(err.message, 'error')
    }
  }

  const reapplyMutes = async (
    movie: string,
    mutes: MuteHit[],
    opts?: { edition?: string; audioTrackIndex?: number }
  ) => {
    setPage('muter')
    setLogOpen(true)
    try {
      await api.post('/api/jobs/mute', {
        movie,
        audio_track_index: opts?.audioTrackIndex ?? selectedTrack,
        edition: opts?.edition ?? (activePreset === 'Custom' ? null : activePreset),
        custom_mutes: mutes,
      })
    } catch (err: any) {
      toast(err.message, 'error')
    }
  }

  const cancelJob = async () => {
    try {
      await api.post('/api/jobs/cancel')
    } catch (err: any) {
      toast(err.message, 'error')
    }
  }

  const checkUpdates = async () => {
    try {
      const info = await api.get<UpdateInfo>('/api/updates/check')
      if (info.error) return toast(`Update check failed: ${info.error}`, 'error')
      if (info.update_available) {
        setInstallerPath('')
        setUpdateInfo(info)
      } else {
        toast(`You're up to date (v${info.current_version}).`, 'success')
      }
    } catch (err: any) {
      toast(err.message, 'error')
    }
  }

  const navItems: { id: NavPage; label: string; icon: any }[] = [
    { id: 'muter', label: 'Muter', icon: ShieldCheck },
    { id: 'verify', label: 'Verify Studio', icon: AudioWaveform },
    { id: 'sceneguard', label: 'Scene Guard', icon: ShieldAlert },
    { id: 'trailer', label: 'Trailer Studio', icon: Clapperboard },
    { id: 'subtitles', label: 'Subtitles', icon: Captions },
    { id: 'dubbing', label: 'Dubbing', icon: Languages },
    { id: 'renamer', label: 'Smart Renamer', icon: FolderEdit },
    { id: 'settings', label: 'Settings', icon: Settings },
  ]

  return (
    <div className="h-screen w-screen flex overflow-hidden bg-[var(--bg-app)] text-[var(--text-primary)]">
      {/* Sidebar */}
      <aside className="w-64 shrink-0 border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] flex flex-col">
        <div className="px-5 py-5 flex items-center gap-3 border-b border-[var(--border-subtle)]">
          <img
            src="/logo.png"
            alt="MovieMuter Pro"
            className="w-9 h-9 rounded-xl ring-1 ring-white/10 shadow-md"
          />
          <div className="min-w-0">
            <div className="text-[15px] font-bold tracking-tight leading-tight">MovieMuter Pro</div>
            <div className="text-[11px] text-[var(--text-muted)] mt-0.5">
              v{health?.version || '4.0.0'} · Local AI
            </div>
          </div>
        </div>

        <nav className="p-3 space-y-1 flex-1">
          {navItems.map(({ id, label, icon: Icon }) => {
            const active = page === id
            const showBusyDot =
              (id === 'muter' && job.busy && (job.job_type === 'analyze' || job.job_type === 'mute')) ||
              (id === 'sceneguard' &&
                job.busy &&
                (job.job_type === 'scene_guard_scan' || job.job_type === 'scene_guard_apply')) ||
              (id === 'trailer' &&
                job.busy &&
                (job.job_type === 'trailer_analyze' || job.job_type === 'trailer_render'))
            const showRedoBadge = id === 'verify' && job.prompt_redo > 0
            return (
              <button
                type="button"
                key={id}
                onClick={() => setPage(id)}
                className={`w-full flex items-center justify-between gap-2.5 px-3.5 py-2.5 rounded-xl text-[13.5px] font-medium transition cursor-pointer ${
                  active
                    ? 'bg-[var(--accent)] text-white shadow-md shadow-[var(--accent)]/20 font-semibold'
                    : 'text-[var(--text-secondary)] hover:text-white hover:bg-[var(--bg-elevated)]'
                }`}
              >
                <span className="flex items-center gap-3">
                  <Icon className="w-[18px] h-[18px] shrink-0" />
                  {label}
                </span>
                {showBusyDot && (
                  <span
                    className={`w-2 h-2 rounded-full animate-pulse ${
                      active ? 'bg-white' : 'bg-[var(--accent)]'
                    }`}
                  />
                )}
                {showRedoBadge && (
                  <span className="px-1.5 py-0.5 rounded-full text-[10.5px] font-bold bg-[var(--danger)] text-white leading-none tabular-nums">
                    {job.prompt_redo}
                  </span>
                )}
              </button>
            )
          })}
        </nav>

        {/* Clickable System Status Card */}
        <div className="p-3 border-t border-[var(--border-subtle)]">
          <button
            type="button"
            onClick={() => setPage('settings')}
            title="Open Settings → AI & Runtimes"
            className="w-full rounded-xl bg-[var(--bg-elevated)]/65 hover:bg-[var(--bg-elevated)] border border-[var(--border-subtle)] p-3 space-y-2 text-xs transition cursor-pointer text-left"
          >
            <div className="flex items-center justify-between">
              <span className="text-[var(--text-muted)]">CUDA GPU</span>
              <span
                className={
                  health?.cuda_installed
                    ? 'text-[var(--success)] font-semibold'
                    : 'text-[var(--warning)] font-medium'
                }
              >
                {health?.cuda_installed ? 'Ready' : 'CPU Mode'}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[var(--text-muted)]">HTDemucs</span>
              <span
                className={
                  health?.htdemucs?.available
                    ? 'text-[#d8b4fe] font-semibold'
                    : 'text-[var(--text-muted)]'
                }
              >
                {health?.htdemucs?.available
                  ? health.htdemucs.has_cuda
                    ? 'CUDA Ready'
                    : 'CPU Ready'
                  : 'Not Installed'}
              </span>
            </div>
            <div className="flex items-center justify-between pt-1.5 border-t border-[var(--border-subtle)]/70">
              <span className="text-[var(--text-muted)]">Backend</span>
              <span className="inline-flex items-center gap-1.5">
                {connected ? (
                  <>
                    <Wifi className="w-3.5 h-3.5 text-[var(--success)]" />
                    <span className="text-[var(--success)] font-medium">Live</span>
                  </>
                ) : (
                  <>
                    <WifiOff className="w-3.5 h-3.5 text-[var(--danger)]" />
                    <span className="text-[var(--danger)] font-medium">Offline</span>
                  </>
                )}
              </span>
            </div>
          </button>
        </div>
      </aside>

      {/* Main Content + Bottom Console Drawer */}
      <div className="flex-1 flex flex-col min-w-0">
        <main className="flex-1 min-h-0 overflow-hidden">
          {page === 'muter' && (
            <MuterPage
              health={health}
              settings={settings}
              presets={presets}
              job={job}
              media={media}
              queue={queue}
              selectedTrack={selectedTrack}
              selectedWords={selectedWords}
              activePreset={activePreset}
              versionTracks={versionTracks}
              onLoadMovie={loadMovie}
              onAddQueue={(paths) => setQueue((p) => Array.from(new Set([...p, ...paths])))}
              onRemoveQueueItem={(path) => setQueue((p) => p.filter((x) => x !== path))}
              onClearQueue={() => setQueue([])}
              onSelectTrack={setSelectedTrack}
              onSelectPreset={selectPreset}
              onToggleWord={toggleWord}
              onSetWords={(words) => {
                setActivePreset('Custom')
                setSelectedWords(words)
              }}
              onSavePreset={savePreset}
              onToggleVersionTrack={(name) =>
                setVersionTracks((p) => (p.includes(name) ? p.filter((x) => x !== name) : [...p, name]))
              }
              onUpdateSetting={updateSettings}
              onAnalyze={startAnalyze}
              onMute={startMute}
              onCancel={cancelJob}
              onOpenVerify={() => setPage('verify')}
              onScanFolder={scanFolder}
            />
          )}

          {page === 'verify' && (
            <VerifyStudioPage
              currentMovie={media?.path || job.current_movie}
              currentOutput={job.output_file}
              currentEdition={activePreset === 'Custom' ? '' : activePreset}
              initialMutes={job.detected_mutes}
              audioTrackIndex={selectedTrack}
              outputAudioTrackIndex={settings?.keep_other_audio_tracks === false ? 0 : selectedTrack}
              onReapplyMutes={reapplyMutes}
              onToast={toast}
            />
          )}

          {page === 'sceneguard' && (
            <SceneGuardPage
              currentMovie={media?.path || job.current_movie}
              latestOutputFile={job.output_file}
              health={health}
              runtime={runtime}
              job={job}
              onCancel={cancelJob}
              onOpenSettings={() => setPage('settings')}
              onToast={toast}
            />
          )}

          {page === 'trailer' && (
            <TrailerPage
              currentMovie={media?.path || job.current_movie}
              latestOutputFile={job.output_file}
              job={job}
              onCancel={cancelJob}
              onToast={toast}
            />
          )}

          {page === 'subtitles' && <SubtitlesPage job={job} onCancel={cancelJob} onToast={toast} />}

          {page === 'dubbing' && (
            <DubbingPage
              health={health}
              settings={settings}
              job={job}
              onCancel={cancelJob}
              onOpenSettings={() => setPage('settings')}
              onUpdateSetting={updateSettings}
              onToast={toast}
            />
          )}

          {page === 'renamer' && <RenamerPage onToast={toast} />}

          {page === 'settings' && settings && (
            <SettingsPage
              settings={settings}
              presets={presets}
              runtime={runtime}
              job={job}
              onSave={updateSettings}
              onDeletePreset={deletePreset}
              onInstallCuda={() => api.post('/api/runtime/cuda/install').catch((e) => toast(e.message, 'error'))}
              onInstallDemucs={() => api.post('/api/runtime/htdemucs/install').catch((e) => toast(e.message, 'error'))}
              onRefreshRuntime={() =>
                api
                  .get<RuntimeStatus>('/api/runtime/status?refresh=true')
                  .then(setRuntime)
                  .catch((err) => console.warn('Failed to refresh runtime status:', err))
              }
              onCancel={cancelJob}
              onCheckUpdates={checkUpdates}
              onToast={toast}
            />
          )}
        </main>

        <LogDrawer
          logs={job.logs}
          open={logOpen}
          onToggle={() => setLogOpen((o) => !o)}
          onClear={() => setJob((p) => ({ ...p, logs: [] }))}
          busy={job.busy}
          statusText={job.status_text}
        />
      </div>

      {/* First-Run Wizard */}
      {settings && !settings.wizard_completed && (
        <FirstRunWizard
          health={health}
          initialModel={settings.whisper_model}
          busy={job.busy}
          progress={job.progress}
          statusText={job.status_text}
          onInstallCuda={() => api.post('/api/runtime/cuda/install').catch((e) => toast(e.message, 'error'))}
          onInstallDemucs={() => api.post('/api/runtime/htdemucs/install').catch((e) => toast(e.message, 'error'))}
          onFinish={async (model) => {
            await updateSettings({ whisper_model: model, wizard_completed: true })
            toast('Setup saved!', 'success')
          }}
        />
      )}

      {/* Update Modal */}
      {updateInfo && (
        <UpdateModal
          info={updateInfo}
          downloading={job.busy && job.job_type === 'update_download'}
          progress={job.progress}
          installerPath={installerPath}
          onDownload={() =>
            api
              .post('/api/updates/download', { url: updateInfo.download_url, sha256: updateInfo.sha256 })
              .catch((e) => toast(e.message, 'error'))
          }
          onLaunch={() => api.post('/api/updates/launch', { path: installerPath }).catch((e) => toast(e.message, 'error'))}
          onClose={() => setUpdateInfo(null)}
        />
      )}

      {/* Toast Stack */}
      <div className="fixed bottom-12 right-4 z-40 flex flex-col gap-2 pointer-events-none">
        {toasts.map((t) => (
          <div
            key={t.id}
            className={`px-3.5 py-2 rounded-xl text-xs font-medium shadow-xl border backdrop-blur-md ${
              t.kind === 'success'
                ? 'bg-[#12261a]/95 border-[var(--success)]/50 text-[#72f592]'
                : t.kind === 'error'
                  ? 'bg-[#2a1214]/95 border-[var(--danger)]/50 text-[#ff8b84]'
                  : 'bg-[#181b22]/95 border-[var(--border-subtle)] text-white'
            }`}
          >
            {t.msg}
          </div>
        ))}
      </div>
    </div>
  )
}
