import { useEffect, useMemo, useState } from 'react'
import { Download, Film, FolderOpen, Languages, Loader2, Play, Square } from 'lucide-react'
import { PageHeader } from '../components/PageHeader'
import { Toggle } from '../components/Toggle'
import {
  api,
  basename,
  getDubbingPreviewUrl,
  nativePickFiles,
  nativeReveal,
  resolveSeparatorFallbackLabel,
  SEP_ENGINE_SHORT_LABELS,
} from '../lib/api'
import type { DubbingLanguage, HealthInfo, JobState, MediaProbe, SettingsMap } from '../lib/types'

interface DubbingPageProps {
  health: HealthInfo | null
  settings: SettingsMap | null
  job: JobState
  onCancel: () => void
  onOpenSettings: () => void
  onUpdateSetting: (updates: Partial<SettingsMap>) => void
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void
}

const SCRIPT_MODES = [
  { id: 'auto', label: 'Auto' },
  { id: 'subtitle', label: 'Subtitle (.srt)' },
  { id: 'whisper_en', label: 'Whisper -> EN' },
  { id: 'nllb', label: 'Offline NLLB-200' },
] as const

const FALLBACK_LANGS: DubbingLanguage[] = [
  { code: 'en', name: 'English', iso3: 'eng', flores: 'eng_Latn' },
  { code: 'es', name: 'Spanish', iso3: 'spa', flores: 'spa_Latn' },
  { code: 'fr', name: 'French', iso3: 'fra', flores: 'fra_Latn' },
  { code: 'de', name: 'German', iso3: 'deu', flores: 'deu_Latn' },
]

function parseStartSec(raw: string): number {
  const txt = raw.trim()
  if (!txt) return 0
  if (txt.includes(':')) {
    const parts = txt.split(':').map((p) => Number(p))
    if (parts.some((n) => !Number.isFinite(n) || n < 0)) return 0
    return parts.reduce((acc, n) => acc * 60 + n, 0)
  }
  const val = Number(txt)
  return Number.isFinite(val) && val >= 0 ? val : 0
}

export function DubbingPage({
  health,
  settings,
  job,
  onCancel,
  onOpenSettings,
  onUpdateSetting,
  onToast,
}: DubbingPageProps) {
  const [languages, setLanguages] = useState<DubbingLanguage[]>(FALLBACK_LANGS)
  const [media, setMedia] = useState<MediaProbe | null>(null)
  const [probing, setProbing] = useState(false)
  const [probeErr, setProbeErr] = useState('')
  const [audioTrack, setAudioTrack] = useState(0)
  const [subStreamIdx, setSubStreamIdx] = useState<string>('')
  const [srtPath, setSrtPath] = useState('')
  const [sourceLang, setSourceLang] = useState('auto')
  const [targetLang, setTargetLang] = useState(settings?.dubbing_target_lang || 'en')
  const [scriptMode, setScriptMode] = useState<(typeof SCRIPT_MODES)[number]['id']>('auto')
  const [sepEngine, setSepEngine] = useState(settings?.vocal_separator_engine || 'htdemucs')
  const [exaggeration, setExaggeration] = useState(Number(settings?.dubbing_exaggeration ?? 0.5))
  const [cfgWeight, setCfgWeight] = useState(Number(settings?.dubbing_cfg_weight ?? 0.3))
  const [keepOrig, setKeepOrig] = useState(settings?.dubbing_keep_original_audio ?? true)
  const [makeDefault, setMakeDefault] = useState(settings?.dubbing_make_default ?? true)
  const [previewStart, setPreviewStart] = useState('01:00')

  useEffect(() => {
    let alive = true
    api.get<{ languages: DubbingLanguage[] }>('/api/dubbing/languages')
      .then((res) => { if (alive && res.languages?.length) setLanguages(res.languages) })
      .catch((err: unknown) => {
        if (alive) console.warn('Could not load dubbing languages:', err)
      })
    return () => { alive = false }
  }, [])

  const dubStatus = health?.dubbing
  const dubReady = Boolean(dubStatus?.available)
  const nllbReady = Boolean(dubStatus?.nllb?.available)
  const sepMap = health?.htdemucs?.engines || {}
  const activeSepCfg = (settings?.vocal_separator_engine || 'htdemucs').toLowerCase()
  const chosenSepAvailable = Boolean(sepMap[sepEngine]?.available)
  const fallbackSepLabel = useMemo(
    () => resolveSeparatorFallbackLabel(sepEngine, activeSepCfg, sepMap),
    [sepEngine, activeSepCfg, sepMap],
  )
  const isDubJob = job.busy && (job.job_type === 'dubbing_preview' || job.job_type === 'dubbing_run' || job.job_type === 'dubbing_install')
  const previewUrl = job.dubbing_preview_wav ? getDubbingPreviewUrl(job.dubbing_preview_wav) : ''
  const textSubs = (media?.subtitle_streams || []).filter((s) => s.is_text)

  const pickVideo = async () => {
    const picked = await nativePickFiles('Select Video to Dub', ['Video Files (*.mkv;*.mp4;*.avi;*.mov;*.m4v)'], false)
    if (!picked[0]) return
    setProbing(true)
    setProbeErr('')
    try {
      const info = await api.post<MediaProbe>('/api/media/probe', { path: picked[0] })
      setMedia(info)
      setAudioTrack(info.recommended_track || 0)
      setSubStreamIdx('')
    } catch (err: unknown) {
      setProbeErr(err instanceof Error ? err.message : 'Failed to inspect video.')
    } finally {
      setProbing(false)
    }
  }

  const startDub = async (isPreview: boolean) => {
    if (!media) return
    onUpdateSetting({
      dubbing_target_lang: targetLang,
      dubbing_exaggeration: exaggeration,
      dubbing_cfg_weight: cfgWeight,
      dubbing_keep_original_audio: keepOrig,
      dubbing_make_default: makeDefault,
    })
    try {
      await api.post(isPreview ? '/api/dubbing/preview' : '/api/dubbing/run', {
        movie: media.path,
        target_lang: targetLang,
        source_lang: sourceLang,
        script_mode: scriptMode,
        srt_path: srtPath.trim() || null,
        subtitle_stream_index: subStreamIdx === '' ? null : Number(subStreamIdx),
        audio_track_index: audioTrack,
        separator_engine: sepEngine,
        whisper_model: settings?.whisper_model || null,
        exaggeration,
        cfg_weight: cfgWeight,
        make_default: makeDefault,
        keep_original_audio: keepOrig,
        preview_start_sec: isPreview ? parseStartSec(previewStart) : null,
        preview_duration_sec: 30,
      })
    } catch (err: unknown) {
      onToast(err instanceof Error ? err.message : 'Failed to start dubbing job.', 'error')
    }
  }

  return (
    <div className="flex-1 overflow-y-auto p-6 space-y-5">
      <PageHeader
        title="AI Voice-Clone Dubbing"
        subtitle="Dub movies locally across 23 languages in each actor's cloned voice while keeping music & SFX intact"
      />

      {!dubReady && (
        <div className="rounded-2xl border border-[var(--warning)]/35 bg-[var(--warning)]/10 p-4 flex items-center justify-between gap-4 flex-wrap">
          <div className="space-y-0.5">
            <div className="text-sm font-semibold text-[var(--text-primary)]">
              Chatterbox Multilingual runtime not installed
            </div>
            <div className="text-xs text-[var(--text-muted)]">
              Installs into an isolated dubbing_venv so your existing Python CUDA setup stays untouched.
            </div>
          </div>
          {job.busy && job.job_type === 'dubbing_install' ? (
            <button type="button" onClick={onCancel} className="h-9 px-4 inline-flex items-center gap-1.5 rounded-xl bg-[var(--danger)] text-white text-xs font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] cursor-pointer">
              <Square className="w-3.5 h-3.5 fill-current" /> Cancel
            </button>
          ) : (
            <button
              type="button"
              disabled={job.busy}
              onClick={() => api.post('/api/dubbing/install').catch((e: unknown) => onToast(e instanceof Error ? e.message : 'Install failed', 'error'))}
              className="h-9 px-4 inline-flex items-center gap-1.5 rounded-xl bg-[var(--accent)] text-white text-xs font-semibold hover:bg-[var(--accent-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] disabled:opacity-40 transition-colors cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" /> Install Dubbing Runtime
            </button>
          )}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-7 space-y-5">
          <section className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-3.5">
            <div className="flex items-center justify-between gap-3">
              <h2 className="text-sm font-semibold flex items-center gap-2"><Film className="w-4 h-4 text-[var(--accent)]" /> Source Video</h2>
              <button type="button" disabled={job.busy || probing} onClick={pickVideo} className="h-9 px-3.5 inline-flex items-center gap-1.5 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] text-xs font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] disabled:opacity-40 transition-colors cursor-pointer">
                {probing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FolderOpen className="w-3.5 h-3.5" />} Select Video
              </button>
            </div>
            {probeErr && <p className="text-xs text-[var(--danger)]">{probeErr}</p>}
            {!media ? (
              <p className="text-xs text-[var(--text-muted)] py-3">Select a movie or episode (.mkv, .mp4) to configure dubbing tracks.</p>
            ) : (
              <div className="space-y-3 text-xs">
                <div className="rounded-xl bg-[var(--bg-elevated)]/60 border border-[var(--border-subtle)] px-3.5 py-2.5">
                  <div className="font-semibold text-[var(--text-primary)] truncate">{media.clean_title || media.filename}</div>
                  <div className="text-[var(--text-muted)] tabular-nums mt-0.5">{media.duration_str} · {media.video_res} · {media.size_mb} MB</div>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <label className="space-y-1">
                    <span className="text-[var(--text-muted)]">Source Audio Track</span>
                    <select value={audioTrack} onChange={(e) => setAudioTrack(Number(e.target.value))} className="w-full h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]">
                      {media.audio_tracks.map((t) => <option key={t.audio_index} value={t.audio_index}>{t.display || `Track ${t.audio_index + 1}`}</option>)}
                    </select>
                  </label>
                  <label className="space-y-1">
                    <span className="text-[var(--text-muted)]">Embedded Subtitle (Optional)</span>
                    <select value={subStreamIdx} onChange={(e) => setSubStreamIdx(e.target.value)} className="w-full h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]">
                      <option value="">None (use .srt or Whisper)</option>
                      {textSubs.map((s) => <option key={s.index} value={String(s.index)}>{s.title || s.language || `Stream #${s.index}`}</option>)}
                    </select>
                  </label>
                </div>
              </div>
            )}
          </section>

          <section className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
            <h2 className="text-sm font-semibold flex items-center gap-2"><Languages className="w-4 h-4 text-[var(--accent)]" /> Languages & Script Source</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Source Language</span>
                <select value={sourceLang} onChange={(e) => setSourceLang(e.target.value)} className="w-full h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]">
                  <option value="auto">Auto-Detect</option>
                  {languages.map((l) => <option key={l.code} value={l.code}>{l.name}</option>)}
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Target Dub Language</span>
                <select value={targetLang} onChange={(e) => setTargetLang(e.target.value)} className="w-full h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]">
                  {languages.map((l) => <option key={l.code} value={l.code}>{l.name}</option>)}
                </select>
              </label>
            </div>
            <div role="radiogroup" aria-label="Dubbing script source" className="grid grid-cols-2 sm:grid-cols-4 gap-2">
              {SCRIPT_MODES.map((m, idx) => {
                const active = scriptMode === m.id
                return (
                  <button
                    key={m.id}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    onClick={() => setScriptMode(m.id)}
                    onKeyDown={(e) => {
                      if (e.key === 'ArrowRight') setScriptMode(SCRIPT_MODES[(idx + 1) % SCRIPT_MODES.length].id)
                      if (e.key === 'ArrowLeft') setScriptMode(SCRIPT_MODES[(idx + SCRIPT_MODES.length - 1) % SCRIPT_MODES.length].id)
                    }}
                    className={`h-9 rounded-lg border text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] cursor-pointer ${active ? 'border-[var(--accent)] bg-[var(--accent)]/15 text-[var(--text-primary)]' : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]'}`}
                  >
                    {m.label}
                  </button>
                )
              })}
            </div>
            <div className="flex gap-2">
              <input type="text" value={srtPath} onChange={(e) => setSrtPath(e.target.value)} placeholder="Optional external .srt script path..." aria-label="External SRT path" className="flex-1 h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]" />
              <button type="button" onClick={async () => { const f = await nativePickFiles('Select Subtitle File', ['Subtitles (*.srt)'], false); if (f[0]) setSrtPath(f[0]) }} className="h-9 px-3 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] text-xs font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] cursor-pointer">Browse</button>
            </div>
            {scriptMode === 'nllb' && !nllbReady && (
              <div className="text-xs text-[var(--warning)] flex items-center justify-between gap-2 flex-wrap">
                <span>NLLB-200 translator (615 MB) is not downloaded yet.</span>
                <button type="button" onClick={onOpenSettings} className="underline font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] cursor-pointer">Open AI & Runtimes</button>
              </div>
            )}
          </section>
        </div>

        <div className="lg:col-span-5 space-y-5">
          <section className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
            <h2 className="text-sm font-semibold">Voice & Stem Settings</h2>
            <label className="block space-y-1 text-xs">
              <span className="text-[var(--text-muted)]">Stem Separation Model</span>
              <select value={sepEngine} onChange={(e) => setSepEngine(e.target.value)} className="w-full h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]">
                {Object.entries(SEP_ENGINE_SHORT_LABELS).map(([id, lbl]) => <option key={id} value={id}>{lbl} ({sepMap[id]?.available ? 'Cached' : 'Not cached'})</option>)}
              </select>
            </label>
            {!chosenSepAvailable && (
              <p className="text-[11px] text-[var(--warning)] bg-[var(--warning)]/10 border border-[var(--warning)]/25 rounded-lg px-3 py-2">
                {SEP_ENGINE_SHORT_LABELS[sepEngine] || sepEngine} is not downloaded — falling back to {fallbackSepLabel}.
              </p>
            )}
            <label className="block space-y-1 text-xs">
              <span className="flex justify-between text-[var(--text-muted)]"><span>Emotion Exaggeration</span><span className="tabular-nums">{exaggeration.toFixed(2)}</span></span>
              <input type="range" min={0} max={1} step={0.05} value={exaggeration} onChange={(e) => setExaggeration(Number(e.target.value))} className="w-full" />
            </label>
            <label className="block space-y-1 text-xs">
              <span className="flex justify-between text-[var(--text-muted)]"><span>Accent / Pacing CFG (lower = cleaner transfer)</span><span className="tabular-nums">{cfgWeight.toFixed(2)}</span></span>
              <input type="range" min={0} max={1} step={0.05} value={cfgWeight} onChange={(e) => setCfgWeight(Number(e.target.value))} className="w-full" />
            </label>
            <div className="divide-y divide-[var(--border-subtle)]/60">
              <Toggle checked={keepOrig} onChange={setKeepOrig} label="Keep original audio track" description="Preserves the untouched foreign track alongside the dub" />
              <Toggle checked={makeDefault} onChange={setMakeDefault} label="Make dubbed track default" description="Players automatically pick the new dubbed audio stream" />
            </div>
          </section>

          <section className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-3.5">
            <div className="flex items-center justify-between"><h2 className="text-sm font-semibold">Preview & Render</h2><span className="text-xs font-semibold tabular-nums text-[var(--accent)]">{isDubJob ? `${job.progress}%` : ''}</span></div>
            <div className="flex gap-2">
              <input type="text" value={previewStart} onChange={(e) => setPreviewStart(e.target.value)} aria-label="Preview start time" placeholder="MM:SS" className="w-24 h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 text-xs tabular-nums focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]" />
              <button type="button" disabled={!media || !dubReady || job.busy} onClick={() => startDub(true)} className="flex-1 h-9 px-3 inline-flex items-center justify-center gap-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] text-xs font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] disabled:opacity-40 transition-colors cursor-pointer">
                <Play className="w-3.5 h-3.5 fill-current" /> Generate 30s Preview
              </button>
            </div>
            {previewUrl && <audio controls src={previewUrl} className="w-full h-9" />}
            {isDubJob ? (
              <div className="space-y-2">
                <div className="h-2 rounded-full bg-[var(--bg-elevated)] overflow-hidden"><div className="h-full bg-[var(--accent)] transition-opacity" style={{ width: `${Math.max(4, job.progress)}%` }} /></div>
                <div className="flex items-center justify-between text-xs text-[var(--text-muted)]"><span>{job.status_text}</span><button type="button" onClick={onCancel} className="text-[var(--danger)] font-semibold cursor-pointer">Cancel</button></div>
              </div>
            ) : (
              <button type="button" disabled={!media || !dubReady || job.busy} onClick={() => startDub(false)} className="w-full h-10 rounded-xl bg-[var(--accent)] text-white text-sm font-semibold hover:bg-[var(--accent-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] disabled:opacity-40 transition-colors cursor-pointer">
                Generate Full Dubbed Movie
              </button>
            )}
            {!job.busy && job.output_file && job.output_file.includes('[Dubbed-') && (
              <div className="flex items-center justify-between gap-2 text-xs rounded-lg bg-[var(--success)]/12 border border-[var(--success)]/30 px-3 py-2">
                <span className="truncate">{basename(job.output_file)}</span>
                <button type="button" onClick={() => nativeReveal(job.output_file)} className="font-semibold text-[var(--success)] shrink-0 cursor-pointer">Reveal</button>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  )
}
