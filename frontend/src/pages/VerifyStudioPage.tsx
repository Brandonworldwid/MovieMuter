import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import WaveSurfer from 'wavesurfer.js'
import {
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Search,
  Trash2,
  Volume2,
} from 'lucide-react'
import { PageHeader } from '../components/PageHeader'
import { api, basename, formatTime, getClipUrl } from '../lib/api'
import type { MuteHit, TranscriptMatch, VerifyQueueItem } from '../lib/types'

interface VerifyStudioPageProps {
  currentMovie: string
  currentOutput: string
  currentEdition?: string
  initialMutes: MuteHit[]
  audioTrackIndex: number
  outputAudioTrackIndex?: number
  onReapplyMutes: (
    movie: string,
    mutes: MuteHit[],
    opts?: { edition?: string; audioTrackIndex?: number }
  ) => void
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void
}

const PAD_SEC = 1.6

const sortMutesChronologically = (items: MuteHit[]) =>
  [...items].sort((a, b) => a.start - b.start || a.end - b.end)

export function VerifyStudioPage({
  currentMovie,
  currentOutput,
  currentEdition,
  initialMutes,
  audioTrackIndex,
  outputAudioTrackIndex,
  onReapplyMutes,
  onToast,
}: VerifyStudioPageProps) {
  const [queue, setQueue] = useState<VerifyQueueItem[]>([])
  const [moviePath, setMoviePath] = useState(currentMovie)
  const [outputPath, setOutputPath] = useState(currentOutput)
  const [edition, setEdition] = useState(currentEdition || '')
  const [trackIdx, setTrackIdx] = useState(audioTrackIndex)
  const [cleanTrackIdx, setCleanTrackIdx] = useState(outputAudioTrackIndex ?? audioTrackIndex)
  const [mutes, setMutes] = useState<MuteHit[]>(() => sortMutesChronologically(initialMutes))
  const [selectedIdx, setSelectedIdx] = useState(0)
  const [hitFilter, setHitFilter] = useState('')
  const [source, setSource] = useState<'clean' | 'orig'>('clean')
  const [playing, setPlaying] = useState(false)
  const [waveLoading, setWaveLoading] = useState(false)
  const [toolTab, setToolTab] = useState<'search' | 'manual'>('search')
  const [searchQ, setSearchQ] = useState('')
  const [searchHits, setSearchHits] = useState<TranscriptMatch[]>([])
  const [searching, setSearching] = useState(false)
  const [manualWord, setManualWord] = useState('')
  const [manualStart, setManualStart] = useState('0')
  const [manualEnd, setManualEnd] = useState('1')

  const waveContainerRef = useRef<HTMLDivElement>(null)
  const wsRef = useRef<WaveSurfer | null>(null)
  const overlayRef = useRef<HTMLDivElement>(null)
  const draggingRef = useRef<'start' | 'end' | null>(null)

  const refreshQueue = useCallback(async () => {
    try {
      const res = await api.get<{ items: VerifyQueueItem[] }>('/api/verify/queue')
      setQueue(res.items || [])
    } catch {
      // ignore
    }
  }, [])

  useEffect(() => {
    refreshQueue()
  }, [refreshQueue])

  useEffect(() => {
    if (currentMovie && !moviePath) setMoviePath(currentMovie)
    if (currentOutput && !outputPath) setOutputPath(currentOutput)
    if (currentEdition && !edition) setEdition(currentEdition)
    if (initialMutes.length > 0 && mutes.length === 0) {
      setMutes(sortMutesChronologically(initialMutes))
    }
  }, [currentMovie, currentOutput, currentEdition, initialMutes, moviePath, outputPath, edition, mutes.length])

  const filteredHits = useMemo(() => {
    const q = hitFilter.trim().toLowerCase()
    return mutes
      .map((hit, idx) => ({ hit, idx }))
      .filter(({ hit }) => !q || hit.word.toLowerCase().includes(q))
  }, [mutes, hitFilter])

  const selectedHit = mutes[selectedIdx] || null

  const clipBounds = useMemo(() => {
    if (!selectedHit) return { start: 0, end: 5 }
    const start = Math.max(0, selectedHit.start - PAD_SEC)
    const end = Math.max(start + 1.0, selectedHit.end + PAD_SEC)
    return { start, end }
  }, [selectedHit?.start, selectedHit?.end, selectedIdx])

  const clipDuration = Math.max(0.5, clipBounds.end - clipBounds.start)
  const activeClipPath = source === 'clean' && outputPath ? outputPath : moviePath

  useEffect(() => {
    if (!waveContainerRef.current || !selectedHit || !activeClipPath) return
    if (wsRef.current) {
      wsRef.current.destroy()
      wsRef.current = null
    }
    setWaveLoading(true)
    setPlaying(false)

    const ws = WaveSurfer.create({
      container: waveContainerRef.current,
      waveColor: source === 'clean' ? '#3b82f6' : '#f59e0b',
      progressColor: source === 'clean' ? '#60a5fa' : '#fbbf24',
      cursorColor: '#ffffff',
      barWidth: 2,
      barGap: 1,
      barRadius: 2,
      height: 152,
      normalize: true,
    })

    ws.on('ready', () => setWaveLoading(false))
    ws.on('play', () => setPlaying(true))
    ws.on('pause', () => setPlaying(false))
    ws.on('finish', () => setPlaying(false))
    ws.on('error', () => setWaveLoading(false))

    const url = getClipUrl({
      path: activeClipPath,
      start: clipBounds.start,
      end: clipBounds.end,
      audioIndex: source === 'clean' && outputPath ? cleanTrackIdx : trackIdx,
    })
    ws.load(url)
    wsRef.current = ws

    return () => {
      ws.destroy()
      wsRef.current = null
    }
  }, [activeClipPath, selectedIdx, source, trackIdx, cleanTrackIdx, outputPath, clipBounds.start, clipBounds.end])

  const updateEdge = useCallback(
    (which: 'start' | 'end', val: number) => {
      setMutes((prev) =>
        prev.map((m, i) => {
          if (i !== selectedIdx) return m
          const rounded = Math.max(0, Math.round(val * 1000) / 1000)
          if (which === 'start') {
            return { ...m, start: Math.min(rounded, m.end - 0.05) }
          }
          return { ...m, end: Math.max(rounded, m.start + 0.05) }
        })
      )
    },
    [selectedIdx]
  )

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!draggingRef.current || !overlayRef.current) return
      const rect = overlayRef.current.getBoundingClientRect()
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)))
      const t = clipBounds.start + ratio * clipDuration
      updateEdge(draggingRef.current, t)
    }
    const onUp = () => {
      draggingRef.current = null
    }
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
    return () => {
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
    }
  }, [clipBounds.start, clipDuration, updateEdge])

  const removeMute = useCallback((idx: number) => {
    setMutes((prev) => {
      const next = prev.filter((_, i) => i !== idx)
      setSelectedIdx((cur) => Math.max(0, Math.min(cur, next.length - 1)))
      return next
    })
  }, [])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
      if (e.code === 'Space') {
        e.preventDefault()
        wsRef.current?.playPause()
      } else if (e.code === 'Tab') {
        e.preventDefault()
        setSource((s) => (s === 'clean' ? 'orig' : 'clean'))
      } else if (e.key === 'Enter' && mutes.length > 0) {
        e.preventDefault()
        setSelectedIdx((i) => Math.min(mutes.length - 1, i + 1))
      } else if (e.key === 'Delete' && selectedHit) {
        removeMute(selectedIdx)
      } else if (e.key === '[' && selectedHit) {
        updateEdge(
          e.shiftKey ? 'end' : 'start',
          (e.shiftKey ? selectedHit.end : selectedHit.start) - 0.025
        )
      } else if (e.key === ']' && selectedHit) {
        updateEdge(
          e.shiftKey ? 'end' : 'start',
          (e.shiftKey ? selectedHit.end : selectedHit.start) + 0.025
        )
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [mutes.length, selectedHit, selectedIdx, removeMute, updateEdge])

  const runTranscriptSearch = async () => {
    if (!moviePath || !searchQ.trim()) return
    setSearching(true)
    try {
      const res = await api.post<{ matches: TranscriptMatch[]; error?: string }>(
        '/api/verify/transcript/search',
        { movie: moviePath, audio_track_index: trackIdx, query: searchQ.trim() }
      )
      setSearchHits(res.matches || [])
      if (res.error) onToast(res.error, 'info')
    } catch (err: any) {
      onToast(err.message, 'error')
    } finally {
      setSearching(false)
    }
  }

  const addMuteHit = (hit: MuteHit) => {
    setMutes((prev) => {
      const next = [...prev, hit].sort((a, b) => a.start - b.start)
      const idx = next.findIndex((x) => x.start === hit.start && x.word === hit.word)
      if (idx >= 0) setSelectedIdx(idx)
      return next
    })
    onToast(`Added mute '${hit.word}' at ${formatTime(hit.start)}`, 'success')
  }

  const selectQueueMovie = (movie: string) => {
    const item = queue.find((q) => q.movie === movie)
    if (!item) return
    setMoviePath(item.movie)
    setOutputPath(item.output_file)
    setEdition(item.edition || '')
    if (typeof item.audio_track_index === 'number') {
      setTrackIdx(item.audio_track_index)
    }
    if (typeof item.output_audio_track_index === 'number') {
      setCleanTrackIdx(item.output_audio_track_index)
    } else if (typeof item.audio_track_index === 'number') {
      setCleanTrackIdx(item.audio_track_index)
    }
    setMutes(sortMutesChronologically(item.mutes || []))
    setSelectedIdx(0)
  }

  const approveItem = async (movie: string) => {
    try {
      await api.post('/api/verify/approve', { movie, approved: true })
      await refreshQueue()
      onToast('Marked as verified & approved.', 'success')
    } catch (err: any) {
      onToast(err.message, 'error')
    }
  }

  const leftPct = selectedHit
    ? Math.max(0, Math.min(100, ((selectedHit.start - clipBounds.start) / clipDuration) * 100))
    : 0
  const rightPct = selectedHit
    ? Math.max(
        leftPct + 1,
        Math.min(100, ((selectedHit.end - clipBounds.start) / clipDuration) * 100)
      )
    : 0

  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-[1440px] mx-auto w-full flex flex-col gap-5 p-6">
        <PageHeader
          title="Verify Studio"
          subtitle={
            moviePath
              ? `${basename(moviePath)}${mutes.length > 0 ? ` · Hit ${selectedIdx + 1} of ${mutes.length}` : ''}`
              : 'Review mute windows, drag boundaries, compare Original vs. Cleaned audio'
          }
          actions={
            <>
              {queue.length > 0 && (
                <select
                  value={queue.some((q) => q.movie === moviePath) ? moviePath : ''}
                  onChange={(e) => selectQueueMovie(e.target.value)}
                  className="h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-[13px] max-w-[260px]"
                  title="Switch between recent processed movies"
                >
                  <option value="" disabled>
                    Recent movies ({queue.length})
                  </option>
                  {queue.map((it) => (
                    <option key={it.movie} value={it.movie}>
                      {it.approved ? '✓ ' : ''}
                      {basename(it.movie)} ({it.mutes?.length || 0})
                    </option>
                  ))}
                </select>
              )}
              <button
                type="button"
                disabled={!moviePath}
                onClick={() => approveItem(moviePath)}
                className="h-10 px-4 inline-flex items-center gap-2 rounded-xl text-sm font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] disabled:opacity-40 cursor-pointer"
              >
                <CheckCircle2 className="w-4 h-4 text-[var(--success)]" />
                Approve
              </button>
              <button
                type="button"
                disabled={!moviePath || mutes.length === 0}
                onClick={() =>
                  onReapplyMutes(moviePath, mutes, {
                    edition: edition || undefined,
                    audioTrackIndex: trackIdx,
                  })
                }
                className="h-10 px-4 inline-flex items-center gap-2 rounded-xl text-sm font-semibold bg-[var(--success)] text-black hover:brightness-110 disabled:opacity-40 cursor-pointer"
              >
                <RefreshCw className="w-4 h-4" />
                Re-Apply Mutes
              </button>
            </>
          }
        />

        {/* Main DAW Layout */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* Left: Full-Height Mute Hits List */}
          <div className="lg:col-span-4 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 flex flex-col gap-3 lg:sticky lg:top-0 lg:max-h-[calc(100vh-210px)]">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold">Mute Hits ({mutes.length})</h2>
              <button
                type="button"
                onClick={refreshQueue}
                className="text-xs text-[var(--accent)] hover:underline cursor-pointer"
              >
                Refresh list
              </button>
            </div>

            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[var(--text-muted)] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={hitFilter}
                onChange={(e) => setHitFilter(e.target.value)}
                placeholder="Filter hits..."
                className="h-9 w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] pl-8 pr-3 text-[13px]"
              />
            </div>

            {mutes.length === 0 ? (
              <p className="text-sm text-[var(--text-muted)] italic py-10 text-center px-3">
                No mute hits loaded yet. Pick a recent movie above or search the transcript on the right.
              </p>
            ) : (
              <div className="space-y-1.5 overflow-y-auto pr-1 flex-1 min-h-[240px]">
                {filteredHits.map(({ hit: m, idx }) => {
                  const active = idx === selectedIdx
                  return (
                    <div
                      key={`${m.word}-${m.start}-${idx}`}
                      className={`group flex items-center justify-between gap-2 px-3 py-2.5 rounded-xl text-[13px] transition border-l-2 ${
                        active
                          ? 'bg-[var(--accent)]/15 border-l-[var(--accent)] text-white'
                          : 'bg-[var(--bg-elevated)]/45 border-l-transparent hover:bg-[var(--bg-elevated)] text-[var(--text-secondary)]'
                      }`}
                    >
                      <button
                        type="button"
                        aria-pressed={active}
                        onClick={() => setSelectedIdx(idx)}
                        className="min-w-0 flex-1 text-left cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] rounded-lg"
                      >
                        <div className="flex items-center gap-2">
                          <span className="font-semibold truncate">{m.word}</span>
                          <span className="text-[11px] px-1.5 py-0.5 rounded bg-black/30 text-[var(--text-muted)] tabular-nums shrink-0">
                            {(m.end - m.start).toFixed(2)}s
                          </span>
                        </div>
                        <div className="text-xs text-[var(--text-muted)] tabular-nums mt-0.5">
                          {formatTime(m.start)} → {formatTime(m.end)}
                        </div>
                      </button>
                      <button
                        type="button"
                        aria-label={`Remove mute for ${m.word}`}
                        onClick={() => removeMute(idx)}
                        className="p-1.5 rounded-lg text-[var(--text-muted)] hover:bg-[var(--danger)]/15 hover:text-[var(--danger)] cursor-pointer opacity-75 group-hover:opacity-100"
                        title="Remove false positive (Delete)"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </div>
                  )
                })}
              </div>
            )}
          </div>

          {/* Right: Waveform Editor + Tabbed Tools */}
          <div className="lg:col-span-8 flex flex-col gap-5">
            {/* Waveform Card */}
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
              <div className="flex items-center justify-between gap-3 flex-wrap">
                <div>
                  <h2 className="text-base font-semibold">
                    {selectedHit ? `Reviewing "${selectedHit.word}"` : 'Waveform Preview'}
                  </h2>
                  {selectedHit && (
                    <p className="text-xs text-[var(--text-muted)] mt-0.5 tabular-nums">
                      Mute window: {formatTime(selectedHit.start)} – {formatTime(selectedHit.end)} (
                      {(selectedHit.end - selectedHit.start).toFixed(3)}s)
                    </p>
                  )}
                </div>

                {/* Prominent A/B Switch */}
                <div className="inline-flex rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-1">
                  <button
                    type="button"
                    onClick={() => setSource('clean')}
                    className={`h-8 px-4 rounded-lg text-xs font-semibold transition cursor-pointer ${
                      source === 'clean'
                        ? 'bg-[var(--accent)] text-white shadow-sm'
                        : 'text-[var(--text-muted)] hover:text-white'
                    }`}
                  >
                    Cleaned
                  </button>
                  <button
                    type="button"
                    onClick={() => setSource('orig')}
                    className={`h-8 px-4 rounded-lg text-xs font-semibold transition cursor-pointer ${
                      source === 'orig'
                        ? 'bg-[#f59e0b] text-black shadow-sm'
                        : 'text-[var(--text-muted)] hover:text-white'
                    }`}
                  >
                    Original
                  </button>
                </div>
              </div>

              {/* Taller Wavesurfer Canvas + Time Ruler */}
              <div className="space-y-1.5">
                <div className="flex justify-between text-[11px] font-mono text-[var(--text-muted)] px-1 tabular-nums">
                  <span>{formatTime(clipBounds.start)}</span>
                  {selectedHit && (
                    <span className="text-[#ff6961]">
                      ■ {formatTime(selectedHit.start)} → {formatTime(selectedHit.end)}
                    </span>
                  )}
                  <span>{formatTime(clipBounds.end)}</span>
                </div>

                <div className="relative rounded-2xl border border-[var(--border-subtle)] bg-[#090a0e] px-3 py-4 select-none">
                  <div ref={waveContainerRef} className="w-full min-h-[152px]" />
                  {selectedHit && (
                    <div
                      ref={overlayRef}
                      className="absolute inset-x-3 top-4 bottom-4 pointer-events-none"
                    >
                      <div
                        className="absolute top-0 bottom-0 bg-[#ff453a]/22 border-x-2 border-[#ff453a] shadow-[0_0_24px_rgba(255,69,58,0.18)]"
                        style={{
                          left: `${leftPct}%`,
                          width: `${Math.max(1, rightPct - leftPct)}%`,
                        }}
                      >
                        <div
                          onMouseDown={(e) => {
                            e.stopPropagation()
                            draggingRef.current = 'start'
                          }}
                          title="Drag start boundary"
                          className="pointer-events-auto absolute -left-2.5 top-0 bottom-0 w-5 cursor-ew-resize flex items-center justify-center group"
                        >
                          <div className="w-2 h-10 rounded-full bg-[#ff453a] shadow-md group-hover:scale-110 transition" />
                        </div>
                        <div
                          onMouseDown={(e) => {
                            e.stopPropagation()
                            draggingRef.current = 'end'
                          }}
                          title="Drag end boundary"
                          className="pointer-events-auto absolute -right-2.5 top-0 bottom-0 w-5 cursor-ew-resize flex items-center justify-center group"
                        >
                          <div className="w-2 h-10 rounded-full bg-[#ff453a] shadow-md group-hover:scale-110 transition" />
                        </div>
                      </div>
                    </div>
                  )}
                  {waveLoading && (
                    <div className="absolute inset-0 flex items-center justify-center bg-black/60 rounded-2xl text-sm text-[var(--text-secondary)]">
                      Extracting preview clip...
                    </div>
                  )}
                  {!selectedHit && (
                    <div className="absolute inset-0 flex items-center justify-center text-sm text-[var(--text-muted)]">
                      Select a mute hit to inspect its waveform
                    </div>
                  )}
                </div>
              </div>

              {/* Transport & Numeric Boundary Controls */}
              <div className="flex items-center justify-between flex-wrap gap-3 pt-1">
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setSelectedIdx((i) => Math.max(0, i - 1))}
                    disabled={selectedIdx <= 0}
                    className="h-10 w-10 inline-flex items-center justify-center rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] disabled:opacity-40 cursor-pointer"
                    title="Previous hit"
                  >
                    <ChevronLeft className="w-4 h-4" />
                  </button>
                  <button
                    type="button"
                    onClick={() => wsRef.current?.playPause()}
                    disabled={!selectedHit}
                    className="h-10 px-5 flex items-center gap-2 rounded-xl text-sm font-semibold bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] disabled:opacity-40 cursor-pointer"
                  >
                    {playing ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 fill-current" />}
                    {playing ? 'Pause' : 'Play Clip'}
                  </button>
                  <button
                    type="button"
                    onClick={() => setSelectedIdx((i) => Math.min(mutes.length - 1, i + 1))}
                    disabled={selectedIdx >= mutes.length - 1}
                    className="h-10 w-10 inline-flex items-center justify-center rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] disabled:opacity-40 cursor-pointer"
                    title="Next hit (Enter)"
                  >
                    <ChevronRight className="w-4 h-4" />
                  </button>
                </div>

                {selectedHit && (
                  <div className="flex items-center gap-2.5 text-[13px]">
                    <label className="flex items-center gap-1.5">
                      <span className="text-[var(--text-muted)]">Start</span>
                      <input
                        type="number"
                        step={0.025}
                        value={selectedHit.start}
                        onChange={(e) => updateEdge('start', Number(e.target.value))}
                        className="h-9 w-28 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 text-[13px] tabular-nums"
                      />
                    </label>
                    <label className="flex items-center gap-1.5">
                      <span className="text-[var(--text-muted)]">End</span>
                      <input
                        type="number"
                        step={0.025}
                        value={selectedHit.end}
                        onChange={(e) => updateEdge('end', Number(e.target.value))}
                        className="h-9 w-28 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 text-[13px] tabular-nums"
                      />
                    </label>
                  </div>
                )}
              </div>

              {/* Shortcut Hints */}
              <div className="pt-3 border-t border-[var(--border-subtle)] flex items-center gap-3 flex-wrap text-xs text-[var(--text-muted)]">
                {[
                  ['Space', 'Play / Pause'],
                  ['Tab', 'A/B Compare'],
                  ['Enter', 'Next'],
                  ['Del', 'Remove'],
                  ['[ / ]', 'Nudge Start ±25ms'],
                  ['Shift + [ / ]', 'Nudge End ±25ms'],
                ].map(([k, desc]) => (
                  <span key={k} className="inline-flex items-center gap-1.5">
                    <kbd className="px-1.5 py-0.5 rounded bg-[var(--bg-elevated)] border border-[var(--border-strong)] font-mono text-[10.5px] text-[var(--text-secondary)]">
                      {k}
                    </kbd>
                    <span>{desc}</span>
                  </span>
                ))}
              </div>
            </div>

            {/* Tabbed Transcript Search & Manual Mute Card */}
            <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
              <div className="inline-flex rounded-xl bg-[var(--bg-elevated)] p-1 border border-[var(--border-subtle)] gap-1">
                <button
                  type="button"
                  onClick={() => setToolTab('search')}
                  className={`flex items-center gap-2 h-9 px-4 rounded-lg text-xs font-semibold transition cursor-pointer ${
                    toolTab === 'search'
                      ? 'bg-[var(--accent)] text-white'
                      : 'text-[var(--text-muted)] hover:text-white'
                  }`}
                >
                  <Search className="w-3.5 h-3.5" />
                  Search Full Transcript
                </button>
                <button
                  type="button"
                  onClick={() => setToolTab('manual')}
                  className={`flex items-center gap-2 h-9 px-4 rounded-lg text-xs font-semibold transition cursor-pointer ${
                    toolTab === 'manual'
                      ? 'bg-[var(--accent)] text-white'
                      : 'text-[var(--text-muted)] hover:text-white'
                  }`}
                >
                  <Volume2 className="w-3.5 h-3.5" />
                  Add Manual Mute
                </button>
              </div>

              {toolTab === 'search' ? (
                <div className="space-y-3">
                  <div className="flex gap-2.5">
                    <input
                      type="text"
                      value={searchQ}
                      onChange={(e) => setSearchQ(e.target.value)}
                      onKeyDown={(e) => e.key === 'Enter' && runTranscriptSearch()}
                      placeholder="Search any word or phrase across the cached movie transcript..."
                      className="flex-1 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3.5 text-sm"
                    />
                    <button
                      type="button"
                      disabled={!moviePath || searching}
                      onClick={runTranscriptSearch}
                      className="h-10 px-5 rounded-xl text-sm font-semibold bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] disabled:opacity-40 cursor-pointer"
                    >
                      {searching ? 'Searching...' : 'Search'}
                    </button>
                  </div>

                  {searchHits.length === 0 ? (
                    <p className="text-xs text-[var(--text-muted)] italic py-2">
                      Find missed profanity or custom phrases without re-transcribing the movie.
                    </p>
                  ) : (
                    <div className="space-y-2 max-h-60 overflow-y-auto pr-1">
                      {searchHits.map((h, i) => (
                        <div
                          key={`${h.start}-${i}`}
                          className="flex items-center justify-between gap-4 px-3.5 py-2.5 rounded-xl bg-[var(--bg-elevated)]/60 border border-[var(--border-subtle)]/60"
                        >
                          <div className="min-w-0 flex-1">
                            <div className="text-xs font-mono text-[var(--accent)] tabular-nums">
                              {formatTime(h.start)} → {formatTime(h.end)}
                            </div>
                            <div className="text-[13px] text-[var(--text-secondary)] mt-0.5 leading-snug">
                              “{h.context}”
                            </div>
                          </div>
                          <button
                            type="button"
                            onClick={() =>
                              addMuteHit({
                                word: h.word,
                                start: Math.max(0, h.start - 0.1),
                                end: h.end + 0.15,
                              })
                            }
                            className="h-9 px-3 inline-flex items-center gap-1.5 rounded-lg text-xs font-semibold bg-[var(--accent)]/15 text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white transition cursor-pointer shrink-0"
                          >
                            <Plus className="w-3.5 h-3.5" />
                            Add
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-12 gap-3 items-end">
                  <label className="sm:col-span-5 space-y-1.5 text-xs">
                    <span className="text-[var(--text-muted)]">Label</span>
                    <input
                      type="text"
                      value={manualWord}
                      onChange={(e) => setManualWord(e.target.value)}
                      placeholder="e.g. Custom mute"
                      className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm"
                    />
                  </label>
                  <label className="sm:col-span-2 space-y-1.5 text-xs">
                    <span className="text-[var(--text-muted)]">Start (s)</span>
                    <input
                      type="number"
                      step={0.1}
                      value={manualStart}
                      onChange={(e) => setManualStart(e.target.value)}
                      className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm tabular-nums"
                    />
                  </label>
                  <label className="sm:col-span-2 space-y-1.5 text-xs">
                    <span className="text-[var(--text-muted)]">End (s)</span>
                    <input
                      type="number"
                      step={0.1}
                      value={manualEnd}
                      onChange={(e) => setManualEnd(e.target.value)}
                      className="w-full h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 text-sm tabular-nums"
                    />
                  </label>
                  <button
                    type="button"
                    onClick={() => {
                      const s = parseFloat(manualStart)
                      const en = parseFloat(manualEnd)
                      if (Number.isNaN(s) || Number.isNaN(en) || en <= s) {
                        onToast('End time must be greater than start time.', 'error')
                        return
                      }
                      addMuteHit({ word: manualWord.trim() || 'manual', start: s, end: en })
                    }}
                    className="sm:col-span-3 h-10 flex items-center justify-center gap-1.5 rounded-xl text-sm font-semibold bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] cursor-pointer"
                  >
                    <Plus className="w-4 h-4" />
                    Add Mute
                  </button>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
