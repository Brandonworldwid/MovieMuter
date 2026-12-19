import { useEffect, useState } from 'react'
import {
  AlignCenter,
  FileText,
  FolderOpen,
  Play,
  Plus,
  Save,
  ShieldAlert,
  Sparkles,
  Square,
  Trash2,
  Wand2,
} from 'lucide-react'
import { api, basename, nativePickFiles, nativePickFolder, nativePickSaveFile } from '../lib/api'
import type { AlignPreviewRow, JobState } from '../lib/types'

interface SubtitlesPageProps {
  job: JobState
  onCancel: () => void
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void
}

type SubTab = 'generate' | 'censor' | 'align'

export function SubtitlesPage({ job, onCancel, onToast }: SubtitlesPageProps) {
  const [tab, setTab] = useState<SubTab>('generate')

  // Generate tab state
  const [genFiles, setGenFiles] = useState<string[]>([])
  const [genModel, setGenModel] = useState('large-v3-turbo')
  const [genLang, setGenLang] = useState('auto')
  const [genTask, setGenTask] = useState<'transcribe' | 'translate'>('transcribe')
  const [genFormat, setGenFormat] = useState<'srt' | 'vtt' | 'ass'>('srt')
  const [genEmbed, setGenEmbed] = useState(false)
  const [genSuppressMusic, setGenSuppressMusic] = useState(true)
  const [genSmartPad, setGenSmartPad] = useState(true)
  const [genOutDir, setGenOutDir] = useState('')

  // Censor tab state
  const [cenFiles, setCenFiles] = useState<string[]>([])
  const [cenPresets, setCenPresets] = useState<Record<string, any>>({})
  const [cenPresetName, setCenPresetName] = useState('')
  const [cenRows, setCenRows] = useState<{ word: string; replace: string }[]>([
    { word: 'fuck', replace: 'f***' },
    { word: 'shit', replace: 's***' },
  ])
  const [cenOutDir, setCenOutDir] = useState('')
  const [cenPreserveCase, setCenPreserveCase] = useState(true)
  const [cenRemux, setCenRemux] = useState(true)

  // Align tab state
  const [alignSub, setAlignSub] = useState('')
  const [alignMovie, setAlignMovie] = useState('')
  const [alignOffset, setAlignOffset] = useState(0)
  const [alignScale, setAlignScale] = useState(1.0)
  const [fpsPresets, setFpsPresets] = useState<{ label: string; scale: number }[]>([])
  const [alignRows, setAlignRows] = useState<AlignPreviewRow[]>([])
  const [alignTotal, setAlignTotal] = useState(0)
  const [alignMsg, setAlignMsg] = useState('')

  useEffect(() => {
    api.get<{ presets: Record<string, any> }>('/api/subtitles/presets')
      .then((r) => {
        setCenPresets(r.presets || {})
        const first = Object.keys(r.presets || {})[0]
        if (first) {
          setCenPresetName(first)
          const raw = r.presets[first]
          if (Array.isArray(raw)) {
            setCenRows(raw.map((x: any) => ({ word: x.word || x.match || '', replace: x.replace || x.replacement || '***' })))
          } else if (raw && typeof raw === 'object') {
            setCenRows(Object.entries(raw).map(([w, rep]) => ({ word: w, replace: String(rep) })))
          }
        }
      })
      .catch(() => {})

    api.get<{ presets: { label: string; scale: number }[] }>('/api/subtitles/fps-presets')
      .then((r) => setFpsPresets(r.presets || []))
      .catch(() => {})
  }, [])

  const applyPreset = (name: string) => {
    setCenPresetName(name)
    const raw = cenPresets[name]
    if (Array.isArray(raw)) {
      setCenRows(raw.map((x: any) => ({ word: x.word || x.match || '', replace: x.replace || x.replacement || '***' })))
    } else if (raw && typeof raw === 'object') {
      setCenRows(Object.entries(raw).map(([w, rep]) => ({ word: w, replace: String(rep) })))
    }
  }

  const startGenerate = async () => {
    if (genFiles.length === 0) return onToast('Add at least one video/audio file.', 'info')
    try {
      await api.post('/api/subtitles/generate', {
        files: genFiles,
        model_name: genModel,
        language: genLang,
        task: genTask,
        format_type: genFormat,
        suppress_music: genSuppressMusic,
        smart_padding: genSmartPad,
        embed_into_video: genEmbed,
        custom_output_dir: genOutDir || null,
      })
      onToast('Started subtitle generation.', 'success')
    } catch (err: any) {
      onToast(err.message, 'error')
    }
  }

  const startCensor = async () => {
    if (cenFiles.length === 0) return onToast('Add at least one video or subtitle file.', 'info')
    const mappings = cenRows
      .filter((r) => r.word.trim())
      .map((r) => ({ word: r.word.trim(), replacement: r.replace }))
    try {
      await api.post('/api/subtitles/censor', {
        files: cenFiles,
        mappings,
        output_dir: cenOutDir || null,
        preserve_case: cenPreserveCase,
        remux_video: cenRemux,
      })
      onToast('Started subtitle censoring.', 'success')
    } catch (err: any) {
      onToast(err.message, 'error')
    }
  }

  const autoFillSuggest = async (idx: number) => {
    const w = cenRows[idx]?.word?.trim()
    if (!w) return
    try {
      const res = await api.get<{ suggested: string }>(`/api/subtitles/suggest?word=${encodeURIComponent(w)}`)
      setCenRows((prev) => prev.map((r, i) => (i === idx ? { ...r, replace: res.suggested } : r)))
    } catch {
      // ignore
    }
  }

  const loadAlignPreview = async (sub: string, off: number, sc: number) => {
    if (!sub) return
    try {
      const res = await api.post<{ total_cues: number; rows: AlignPreviewRow[] }>('/api/subtitles/align/preview', {
        sub_path: sub,
        offset_sec: off,
        scale: sc,
      })
      setAlignTotal(res.total_cues)
      setAlignRows(res.rows || [])
    } catch (err: any) {
      onToast(err.message, 'error')
    }
  }

  const runAutoAlign = async () => {
    if (!alignSub || !alignMovie) return onToast('Select both a subtitle file and a reference movie.', 'info')
    try {
      const res = await api.post<{ scale: number; offset_sec: number; inliers: number; total_anchors: number }>(
        '/api/subtitles/align/auto',
        { sub_path: alignSub, movie_path: alignMovie, allow_scale: true }
      )
      setAlignOffset(res.offset_sec)
      setAlignScale(res.scale)
      setAlignMsg(`Aligned via RANSAC (${res.inliers}/${res.total_anchors} anchors): offset ${res.offset_sec >= 0 ? '+' : ''}${res.offset_sec}s, scale ${res.scale}×`)
      await loadAlignPreview(alignSub, res.offset_sec, res.scale)
      onToast('Subtitle auto-aligned!', 'success')
    } catch (err: any) {
      onToast(err.message, 'error')
    }
  }

  const saveAligned = async () => {
    if (!alignSub) return
    const defaultName = basename(alignSub).replace(/\.[^.]+$/, '') + '_aligned.srt'
    const outPath = await nativePickSaveFile(defaultName, ['SubRip (*.srt)', 'WebVTT (*.vtt)', 'ASS (*.ass)'])
    if (!outPath) return
    try {
      const res = await api.post<{ cue_count: number; output_path: string }>('/api/subtitles/align/save', {
        sub_path: alignSub,
        out_path: outPath,
        offset_sec: alignOffset,
        scale: alignScale,
      })
      onToast(`Saved ${res.cue_count} aligned cues to ${basename(res.output_path)}`, 'success')
    } catch (err: any) {
      onToast(err.message, 'error')
    }
  }

  return (
    <div className="h-full flex flex-col gap-4 p-5 overflow-y-auto">
      {/* Sub-tab bar */}
      <div className="inline-flex rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-1 w-fit gap-1">
        {(
          [
            ['generate', 'AI Generate', Sparkles],
            ['censor', 'Censor Subtitles', ShieldAlert],
            ['align', 'Sync & Align', AlignCenter],
          ] as const
        ).map(([id, label, Icon]) => (
          <button
            key={id}
            onClick={() => setTab(id)}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold transition cursor-pointer ${
              tab === id
                ? 'bg-[var(--accent)] text-white'
                : 'text-[var(--text-muted)] hover:text-white'
            }`}
          >
            <Icon className="w-3.5 h-3.5" />
            {label}
          </button>
        ))}
      </div>

      {/* GENERATE TAB */}
      {tab === 'generate' && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          <div className="xl:col-span-7 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Source Media ({genFiles.length})
              </h3>
              <div className="flex gap-2">
                <button
                  onClick={async () => {
                    const f = await nativePickFiles('Select Videos for Subtitles')
                    if (f.length) setGenFiles((p) => Array.from(new Set([...p, ...f])))
                  }}
                  className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-[var(--accent)] text-white cursor-pointer"
                >
                  + Add Files
                </button>
                {genFiles.length > 0 && (
                  <button
                    onClick={() => setGenFiles([])}
                    className="px-2.5 py-1.5 rounded-lg text-xs bg-[var(--bg-elevated)] text-[var(--text-muted)] cursor-pointer"
                  >
                    Clear
                  </button>
                )}
              </div>
            </div>
            <div className="space-y-1.5 max-h-72 overflow-y-auto">
              {genFiles.length === 0 ? (
                <p className="text-xs text-[var(--text-muted)] italic py-8 text-center">
                  Add movies or episodes to generate synced Whisper subtitles.
                </p>
              ) : (
                genFiles.map((f) => (
                  <div key={f} className="flex items-center justify-between px-3 py-2 rounded-lg bg-[var(--bg-elevated)]/60 text-xs">
                    <span className="flex items-center gap-2 truncate">
                      <FileText className="w-3.5 h-3.5 text-[var(--accent)] shrink-0" />
                      <span className="truncate" title={f}>{basename(f)}</span>
                    </span>
                    <button
                      onClick={() => setGenFiles((p) => p.filter((x) => x !== f))}
                      className="text-[var(--text-muted)] hover:text-[var(--danger)] cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>

          <div className="xl:col-span-5 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Subtitle Options
            </h3>
            <div className="grid grid-cols-2 gap-2.5 text-xs">
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Whisper Model</span>
                <select value={genModel} onChange={(e) => setGenModel(e.target.value)} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2">
                  <option value="large-v3">large-v3 (Best)</option>
                  <option value="large-v3-turbo">large-v3-turbo (Fast)</option>
                  <option value="medium">medium</option>
                  <option value="medium.en">medium.en</option>
                  <option value="small">small</option>
                  <option value="base.en">base.en</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Language</span>
                <select value={genLang} onChange={(e) => setGenLang(e.target.value)} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2">
                  <option value="auto">Auto-detect</option>
                  <option value="en">English</option>
                  <option value="es">Spanish</option>
                  <option value="fr">French</option>
                  <option value="de">German</option>
                  <option value="hi">Hindi</option>
                  <option value="ja">Japanese</option>
                  <option value="ko">Korean</option>
                  <option value="af">Afrikaans</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Task</span>
                <select value={genTask} onChange={(e) => setGenTask(e.target.value as any)} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2">
                  <option value="transcribe">Transcribe</option>
                  <option value="translate">Translate to English</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--text-muted)]">Format</span>
                <select value={genFormat} onChange={(e) => setGenFormat(e.target.value as any)} className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-2">
                  <option value="srt">SRT (.srt)</option>
                  <option value="vtt">WebVTT (.vtt)</option>
                  <option value="ass">ASS (.ass)</option>
                </select>
              </label>
            </div>

            <div className="flex gap-2">
              <input
                value={genOutDir}
                onChange={(e) => setGenOutDir(e.target.value)}
                placeholder="Output folder (blank = next to video)"
                className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5 text-xs"
              />
              <button
                onClick={async () => {
                  const d = await nativePickFolder('Subtitle Output Folder')
                  if (d) setGenOutDir(d)
                }}
                className="p-2 rounded-lg bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] cursor-pointer"
              >
                <FolderOpen className="w-4 h-4" />
              </button>
            </div>

            <div className="space-y-1.5 text-xs">
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={genSuppressMusic} onChange={(e) => setGenSuppressMusic(e.target.checked)} />
                Suppress music & non-speech cues
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={genSmartPad} onChange={(e) => setGenSmartPad(e.target.checked)} />
                Smart reading-time padding
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={genEmbed} onChange={(e) => setGenEmbed(e.target.checked)} />
                Embed generated subtitles into new video copy
              </label>
            </div>

            {job.busy && job.job_type === 'subtitle_generate' ? (
              <button onClick={onCancel} className="w-full py-2.5 rounded-xl text-xs font-semibold bg-[var(--danger)] text-white flex items-center justify-center gap-2 cursor-pointer">
                <Square className="w-3.5 h-3.5 fill-current" /> Cancel ({job.progress}%)
              </button>
            ) : (
              <button
                disabled={job.busy || genFiles.length === 0}
                onClick={startGenerate}
                className="w-full py-2.5 rounded-xl text-xs font-semibold bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] disabled:opacity-40 flex items-center justify-center gap-2 cursor-pointer"
              >
                <Play className="w-3.5 h-3.5 fill-current" /> Generate Subtitles
              </button>
            )}
          </div>
        </div>
      )}

      {/* CENSOR TAB */}
      {tab === 'censor' && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          <div className="xl:col-span-5 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Files ({cenFiles.length})
              </h3>
              <button
                onClick={async () => {
                  const f = await nativePickFiles('Select Video or Subtitle Files')
                  if (f.length) setCenFiles((p) => Array.from(new Set([...p, ...f])))
                }}
                className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-[var(--accent)] text-white cursor-pointer"
              >
                + Add Files
              </button>
            </div>
            <div className="space-y-1.5 max-h-52 overflow-y-auto">
              {cenFiles.map((f) => (
                <div key={f} className="flex items-center justify-between px-3 py-1.5 rounded-lg bg-[var(--bg-elevated)]/60 text-xs">
                  <span className="truncate">{basename(f)}</span>
                  <button onClick={() => setCenFiles((p) => p.filter((x) => x !== f))} className="text-[var(--text-muted)] hover:text-[var(--danger)] cursor-pointer">
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
            <div className="flex gap-2">
              <input value={cenOutDir} onChange={(e) => setCenOutDir(e.target.value)} placeholder="Output folder (optional)" className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5 text-xs" />
              <button onClick={async () => { const d = await nativePickFolder(); if (d) setCenOutDir(d) }} className="p-2 rounded-lg bg-[var(--bg-elevated)] cursor-pointer">
                <FolderOpen className="w-4 h-4" />
              </button>
            </div>
            <div className="space-y-1.5 text-xs">
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={cenPreserveCase} onChange={(e) => setCenPreserveCase(e.target.checked)} />
                Preserve original capitalization
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={cenRemux} onChange={(e) => setCenRemux(e.target.checked)} />
                Remux censored subtitle back into video files
              </label>
            </div>
            <button
              disabled={job.busy || cenFiles.length === 0}
              onClick={startCensor}
              className="w-full py-2.5 rounded-xl text-xs font-semibold bg-[var(--success)] text-black hover:brightness-110 disabled:opacity-40 cursor-pointer"
            >
              Censor Subtitles
            </button>
          </div>

          <div className="xl:col-span-7 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-3">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Replacement Mappings ({cenRows.length})
              </h3>
              <div className="flex items-center gap-2">
                <select value={cenPresetName} onChange={(e) => applyPreset(e.target.value)} className="rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 py-1 text-xs">
                  {Object.keys(cenPresets).map((n) => (
                    <option key={n} value={n}>{n}</option>
                  ))}
                </select>
                <button
                  onClick={() => setCenRows((p) => [...p, { word: '', replace: '***' }])}
                  className="flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5" /> Row
                </button>
              </div>
            </div>

            <div className="space-y-1.5 max-h-80 overflow-y-auto pr-1">
              {cenRows.map((row, idx) => (
                <div key={idx} className="flex items-center gap-2">
                  <input
                    value={row.word}
                    onChange={(e) => setCenRows((p) => p.map((r, i) => (i === idx ? { ...r, word: e.target.value } : r)))}
                    placeholder="Word..."
                    className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5 text-xs"
                  />
                  <span className="text-[var(--text-muted)] text-xs">→</span>
                  <input
                    value={row.replace}
                    onChange={(e) => setCenRows((p) => p.map((r, i) => (i === idx ? { ...r, replace: e.target.value } : r)))}
                    placeholder="Replacement..."
                    className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5 text-xs"
                  />
                  <button
                    onClick={() => autoFillSuggest(idx)}
                    title="Auto-suggest censored text"
                    className="p-1.5 rounded-lg bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] text-[var(--accent)] cursor-pointer"
                  >
                    <Wand2 className="w-3.5 h-3.5" />
                  </button>
                  <button
                    onClick={() => setCenRows((p) => p.filter((_, i) => i !== idx))}
                    className="p-1.5 rounded-lg text-[var(--text-muted)] hover:text-[var(--danger)] cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ALIGN TAB */}
      {tab === 'align' && (
        <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <div className="flex gap-2">
              <input value={alignSub} onChange={(e) => setAlignSub(e.target.value)} placeholder="Subtitle file (.srt / .vtt / .ass)..." className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-2 text-xs" />
              <button
                onClick={async () => {
                  const f = await nativePickFiles('Select Subtitle File', ['Subtitles (*.srt;*.vtt;*.ass;*.ssa)'], false)
                  if (f[0]) {
                    setAlignSub(f[0])
                    await loadAlignPreview(f[0], alignOffset, alignScale)
                  }
                }}
                className="px-3 py-2 rounded-lg text-xs font-medium bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] cursor-pointer"
              >
                Browse
              </button>
            </div>
            <div className="flex gap-2">
              <input value={alignMovie} onChange={(e) => setAlignMovie(e.target.value)} placeholder="Reference movie (optional for Whisper auto-sync)..." className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-2 text-xs" />
              <button
                onClick={async () => {
                  const f = await nativePickFiles('Select Reference Movie', ['Video Files (*.mkv;*.mp4;*.avi;*.mov)'], false)
                  if (f[0]) setAlignMovie(f[0])
                }}
                className="px-3 py-2 rounded-lg text-xs font-medium bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] cursor-pointer"
              >
                Browse
              </button>
              <button
                onClick={runAutoAlign}
                className="px-3 py-2 rounded-lg text-xs font-semibold bg-[var(--accent)] text-white whitespace-nowrap cursor-pointer"
              >
                Auto-Align
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs bg-[var(--bg-elevated)]/50 rounded-xl p-3 border border-[var(--border-subtle)]">
            <label className="flex items-center gap-2">
              <span className="text-[var(--text-muted)]">Offset (s):</span>
              <input
                type="number"
                step={0.1}
                value={alignOffset}
                onChange={(e) => {
                  const v = Number(e.target.value)
                  setAlignOffset(v)
                  if (alignSub) loadAlignPreview(alignSub, v, alignScale)
                }}
                className="w-24 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-subtle)] px-2 py-1 tabular-nums"
              />
            </label>
            <label className="flex items-center gap-2 flex-1 min-w-[220px]">
              <span className="text-[var(--text-muted)]">FPS Preset:</span>
              <select
                value={alignScale}
                onChange={(e) => {
                  const v = Number(e.target.value)
                  setAlignScale(v)
                  if (alignSub) loadAlignPreview(alignSub, alignOffset, v)
                }}
                className="flex-1 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-subtle)] px-2.5 py-1"
              >
                {fpsPresets.map((p) => (
                  <option key={p.label} value={p.scale}>{p.label}</option>
                ))}
                <option value={alignScale}>Custom ({alignScale}×)</option>
              </select>
            </label>
            <button
              disabled={!alignSub}
              onClick={saveAligned}
              className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-[var(--success)] text-black disabled:opacity-40 cursor-pointer"
            >
              <Save className="w-3.5 h-3.5" /> Save Aligned
            </button>
          </div>

          {alignMsg && <div className="text-xs text-[var(--success)] font-medium">{alignMsg}</div>}

          <div className="rounded-xl border border-[var(--border-subtle)] overflow-hidden">
            <div className="max-h-72 overflow-y-auto">
              <table className="w-full text-xs text-left">
                <thead className="bg-[var(--bg-elevated)] text-[var(--text-muted)] sticky top-0">
                  <tr>
                    <th className="px-3 py-2 w-12">#</th>
                    <th className="px-3 py-2">Original</th>
                    <th className="px-3 py-2">Aligned</th>
                    <th className="px-3 py-2">Text</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]">
                  {alignRows.length === 0 ? (
                    <tr>
                      <td colSpan={4} className="px-3 py-8 text-center text-[var(--text-muted)] italic">
                        Load a subtitle file to preview timing changes{alignTotal > 0 ? ` (${alignTotal} cues)` : ''}.
                      </td>
                    </tr>
                  ) : (
                    alignRows.map((r) => (
                      <tr key={r.index} className="hover:bg-white/5">
                        <td className="px-3 py-1.5 text-[var(--text-muted)] tabular-nums">{r.index}</td>
                        <td className="px-3 py-1.5 tabular-nums whitespace-nowrap text-[var(--text-muted)]">
                          {r.orig_start} → {r.orig_end}
                        </td>
                        <td className="px-3 py-1.5 tabular-nums whitespace-nowrap text-[var(--accent)]">
                          {r.new_start} → {r.new_end}
                        </td>
                        <td className="px-3 py-1.5 truncate max-w-[360px]">{r.text}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
