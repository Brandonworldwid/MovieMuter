import { useCallback, useEffect, useMemo, useState } from 'react'
import { Clapperboard, ExternalLink, FolderOpen, Plus, RotateCcw, Sparkles } from 'lucide-react'
import { PageHeader } from '../components/PageHeader'
import { TrailerClipCard } from '../components/TrailerClipCard'
import { TrailerControls } from '../components/TrailerControls'
import { api, basename, nativeOpenPath, nativeReveal } from '../lib/api'
import type { JobState, TrailerClipItem, TrailerStoryboardResult, TrailerStyle } from '../lib/types'

interface TrailerPageProps {
  currentMovie: string
  latestOutputFile: string
  job: JobState
  onCancel: () => void
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void
}

export function TrailerPage({
  currentMovie,
  latestOutputFile,
  job,
  onCancel,
  onToast,
}: TrailerPageProps) {
  const [videoPath, setVideoPath] = useState(currentMovie || '')
  const [style, setStyle] = useState<TrailerStyle>('epic_action')
  const [targetDuration, setTargetDuration] = useState(60)
  const [spoilerSafe, setSpoilerSafe] = useState(true)
  const [titleText, setTitleText] = useState('')
  const [taglineText, setTaglineText] = useState('COMING SOON')
  const [includeTitleCards, setIncludeTitleCards] = useState(true)
  const [sfxEnabled, setSfxEnabled] = useState(true)
  const [musicPath, setMusicPath] = useState('')
  const [musicVolume, setMusicVolume] = useState(0.35)
  const [outputFormat, setOutputFormat] = useState<'mp4' | 'mkv'>('mp4')

  const [storyboard, setStoryboard] = useState<TrailerStoryboardResult | null>(null)
  const [clips, setClips] = useState<TrailerClipItem[]>([])
  const [loadingCache, setLoadingCache] = useState(false)
  const [errorMsg, setErrorMsg] = useState('')
  const [dirty, setDirty] = useState(false)
  const [lastOutput, setLastOutput] = useState('')

  const loadCache = useCallback(async (path: string) => {
    if (!path) return
    setLoadingCache(true)
    setErrorMsg('')
    try {
      const res = await api.get<{ found: boolean; storyboard: TrailerStoryboardResult | null }>(
        `/api/trailer/cache?path=${encodeURIComponent(path)}`
      )
      if (res.found && res.storyboard) {
        const sb = res.storyboard
        setStoryboard(sb)
        setClips(sb.clips || [])
        setStyle(sb.style || 'epic_action')
        setTargetDuration(sb.target_duration || 60)
        setSpoilerSafe(Boolean(sb.spoiler_safe))
        setTitleText(sb.title_text || '')
        setTaglineText(sb.tagline_text || 'COMING SOON')
        setDirty(false)
      } else {
        setStoryboard(null)
        setClips([])
        setDirty(false)
      }
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : 'Could not load cached storyboard.')
    } finally {
      setLoadingCache(false)
    }
  }, [])

  useEffect(() => {
    if (videoPath) {
      setLastOutput('')
      loadCache(videoPath)
    }
  }, [videoPath, loadCache])

  useEffect(() => {
    if (job.trailer_result && job.trailer_result.video_path === videoPath) {
      setStoryboard(job.trailer_result)
      setClips(job.trailer_result.clips || [])
      if (job.trailer_result.title_text) setTitleText(job.trailer_result.title_text)
      setDirty(false)
    }
  }, [job.trailer_result, videoPath])

  useEffect(() => {
    if (
      !job.busy &&
      job.output_file &&
      job.output_file.includes('[Trailer]') &&
      job.current_movie === videoPath
    ) {
      setLastOutput(job.output_file)
    }
  }, [job.busy, job.output_file, job.current_movie, videoPath])

  const totalRuntime = useMemo(
    () => clips.reduce((acc, it) => acc + (it.kind === 'title_card' ? it.duration : Math.max(0, it.end - it.start)), 0),
    [clips]
  )

  const isBusyTrailer =
    job.busy && (job.job_type === 'trailer_analyze' || job.job_type === 'trailer_render')

  const handleGenerate = async () => {
    if (!videoPath) {
      onToast('Pick a source video first.', 'info')
      return
    }
    setErrorMsg('')
    setLastOutput('')
    try {
      await api.post('/api/trailer/analyze', {
        video_path: videoPath,
        style,
        target_duration: targetDuration,
        spoiler_safe: spoilerSafe,
        title_text: titleText,
        tagline_text: taglineText,
        include_title_cards: includeTitleCards,
        sfx_enabled: sfxEnabled,
      })
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Failed to start trailer analysis.'
      setErrorMsg(msg)
      onToast(msg, 'error')
    }
  }

  const handleRender = async () => {
    if (!videoPath || clips.length === 0) {
      onToast('Generate or add at least one storyboard clip first.', 'info')
      return
    }
    setErrorMsg('')
    setLastOutput('')
    try {
      await api.post('/api/trailer/render', {
        video_path: videoPath,
        clips,
        output_format: outputFormat,
        sfx_enabled: sfxEnabled,
        music_path: musicPath.trim() || null,
        music_volume: musicVolume,
        title_text: titleText,
      })
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Failed to start trailer render.'
      setErrorMsg(msg)
      onToast(msg, 'error')
    }
  }

  const updateClip = (id: string, patch: Partial<TrailerClipItem>) => {
    setClips((prev) => prev.map((it) => (it.id === id ? { ...it, ...patch } : it)))
    setDirty(true)
  }

  const moveClip = (index: number, delta: -1 | 1) => {
    setClips((prev) => {
      const nextIdx = index + delta
      if (nextIdx < 0 || nextIdx >= prev.length) return prev
      const copy = [...prev]
      const [moved] = copy.splice(index, 1)
      copy.splice(nextIdx, 0, moved)
      return copy
    })
    setDirty(true)
  }

  const removeClip = (id: string) => {
    setClips((prev) => prev.filter((it) => it.id !== id))
    setDirty(true)
  }

  const addTitleCard = () => {
    setClips((prev) => [
      ...prev,
      {
        id: `card_${Date.now()}`, kind: 'title_card', act: 2, act_label: 'Act 2 · Tension',
        start: 0, end: 0, duration: 2.5, score: 1, reason: 'Custom title card',
        quote: '', thumb_file: '', title_text: titleText || 'COMING SOON',
        subtitle_text: taglineText || '', sfx: sfxEnabled ? 'boom' : 'none',
      },
    ])
    setDirty(true)
  }

  const resetStoryboard = () => {
    if (!storyboard) return
    setClips(storyboard.clips || [])
    setDirty(false)
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-[1440px] mx-auto w-full flex flex-col gap-5 p-6">
        <PageHeader
          title="Trailer Studio"
          subtitle="Build 3-act, spoiler-safe theatrical trailers offline with synthesized SFX, title cards, and ducked music"
        />

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          <TrailerControls
            videoPath={videoPath} setVideoPath={setVideoPath}
            currentMovie={currentMovie} latestOutputFile={latestOutputFile}
            style={style} setStyle={setStyle}
            targetDuration={targetDuration} setTargetDuration={setTargetDuration}
            spoilerSafe={spoilerSafe} setSpoilerSafe={setSpoilerSafe}
            titleText={titleText} setTitleText={setTitleText}
            taglineText={taglineText} setTaglineText={setTaglineText}
            includeTitleCards={includeTitleCards} setIncludeTitleCards={setIncludeTitleCards}
            sfxEnabled={sfxEnabled} setSfxEnabled={setSfxEnabled}
            musicPath={musicPath} setMusicPath={setMusicPath}
            musicVolume={musicVolume} setMusicVolume={setMusicVolume}
            outputFormat={outputFormat} setOutputFormat={setOutputFormat}
            job={job} isBusyTrailer={isBusyTrailer}
            onGenerate={handleGenerate} onCancel={onCancel}
          />

          <div className="lg:col-span-7 space-y-4">
            {errorMsg && (
              <div role="alert" className="rounded-xl border border-[var(--danger)]/40 bg-[var(--danger)]/10 px-4 py-3 text-xs text-[var(--danger)]">
                {errorMsg}
              </div>
            )}

            {lastOutput && (
              <div className="rounded-2xl border border-[var(--success)]/40 bg-[var(--success)]/10 p-4 flex items-center justify-between gap-3 flex-wrap">
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-[var(--success)] flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5" /> Trailer rendered cleanly
                  </div>
                  <div className="text-[11.5px] text-[var(--text-secondary)] truncate mt-0.5">{basename(lastOutput)}</div>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() => nativeOpenPath(lastOutput)}
                    className="h-8 px-3 inline-flex items-center gap-1.5 rounded-lg bg-[var(--success)] text-black text-xs font-semibold hover:brightness-110 cursor-pointer"
                  >
                    <ExternalLink className="w-3.5 h-3.5" /> Open Trailer
                  </button>
                  <button
                    type="button"
                    onClick={() => nativeReveal(lastOutput)}
                    className="h-8 px-3 inline-flex items-center gap-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-xs font-semibold hover:bg-[var(--bg-hover)] cursor-pointer"
                  >
                    <FolderOpen className="w-3.5 h-3.5" /> Reveal
                  </button>
                </div>
              </div>
            )}

            {/* Storyboard Toolbar */}
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 flex items-center justify-between gap-3 flex-wrap">
              <div className="flex items-center gap-3 text-xs flex-wrap">
                <span className="font-semibold text-[var(--text-primary)] tabular-nums">
                  {clips.length} item{clips.length === 1 ? '' : 's'}
                </span>
                <span className="text-[var(--text-muted)] tabular-nums">
                  Runtime: <strong className="text-[var(--text-primary)]">{totalRuntime.toFixed(1)}s</strong>
                </span>
                {dirty && <span className="text-[var(--warning)] font-semibold">Edited</span>}
              </div>

              <div className="flex items-center gap-2 flex-wrap">
                <button
                  type="button"
                  disabled={job.busy}
                  onClick={addTitleCard}
                  className="h-8 px-2.5 inline-flex items-center gap-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-xs font-semibold hover:bg-[var(--bg-hover)] disabled:opacity-40 cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5" /> Add Title Card
                </button>
                {dirty && storyboard && (
                  <button
                    type="button"
                    disabled={job.busy}
                    onClick={resetStoryboard}
                    className="h-8 px-2.5 inline-flex items-center gap-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-xs font-semibold hover:bg-[var(--bg-hover)] disabled:opacity-40 cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" /> Reset
                  </button>
                )}
                <button
                  type="button"
                  disabled={job.busy || clips.length === 0}
                  onClick={handleRender}
                  className="h-8 px-3.5 rounded-lg bg-[var(--success)] text-black text-xs font-semibold hover:brightness-110 disabled:opacity-40 cursor-pointer"
                >
                  Render Trailer
                </button>
              </div>
            </div>

            {storyboard?.notes && storyboard.notes.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {storyboard.notes.map((n) => (
                  <span
                    key={n}
                    className="px-2.5 py-1 rounded-lg bg-[var(--bg-elevated)]/70 border border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)]"
                  >
                    {n}
                  </span>
                ))}
              </div>
            )}

            {loadingCache ? (
              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-10 text-center text-sm text-[var(--text-muted)]">
                Checking cached storyboard...
              </div>
            ) : clips.length === 0 ? (
              <div className="rounded-2xl border border-dashed border-[var(--border-subtle)] bg-[var(--bg-surface)]/50 p-12 text-center space-y-2">
                <Clapperboard className="w-8 h-8 mx-auto text-[var(--text-muted)]" />
                <p className="text-sm text-[var(--text-secondary)]">
                  Pick a movie and click <strong>Generate Storyboard</strong> to build an editable 3-act trailer.
                </p>
                <p className="text-xs text-[var(--text-muted)]">
                  Zero extra downloads — automatically uses cached Whisper transcripts or subtitles when available.
                </p>
              </div>
            ) : (
              <div className="space-y-3">
                {clips.map((item, idx) => (
                  <TrailerClipCard
                    key={item.id} item={item} index={idx} total={clips.length}
                    movieDuration={storyboard?.duration || 3600}
                    onUpdate={updateClip} onMove={moveClip} onRemove={removeClip}
                  />
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
