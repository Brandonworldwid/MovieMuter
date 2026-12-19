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
import { api, basename, formatTime, getClipUrl } from '../lib/api'
import type { MuteHit, TranscriptMatch, VerifyQueueItem } from '../lib/types'

interface VerifyStudioPageProps {
  currentMovie: string
  currentOutput: string
  initialMutes: MuteHit[]
  audioTrackIndex: number
  onReapplyMutes: (movie: string, mutes: MuteHit[]) => void
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void
}

const PAD_SEC = 1.6

export function VerifyStudioPage({
  currentMovie,
  currentOutput,
  initialMutes,
  audioTrackIndex,
  onReapplyMutes,
  onToast,
}: VerifyStudioPageProps) {
  const [queue, setQueue] = useState<VerifyQueueItem[]>([])
  const [moviePath, setMoviePath] = useState(currentMovie)
  const [outputPath, setOutputPath] = useState(currentOutput)
  const [mutes, setMutes] = useState<MuteHit[]>(initialMutes)
  const [selectedIdx, setSelectedIdx] = useState(0)
  const [source, setSource] = useState<'clean' | 'orig'>('clean')
  const [playing, setPlaying] = useState(false)
  const [waveLoading, setWaveLoading] = useState(false)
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
    if (initialMutes.length > 0 && mutes.length === 0) setMutes(initialMutes)
  }, [currentMovie, currentOutput, initialMutes, moviePath, outputPath, mutes.length])

  const selectedHit = mutes[selectedIdx] || null

  const clipBounds = useMemo(() => {
    if (!selectedHit) return { start: 0, end: 5 }
    const start = Math.max(0, selectedHit.start - PAD_SEC)
    const end = Math.max(start + 1.0, selectedHit.end + PAD_SEC)
    return { start, end }
  }, [selectedHit?.start, selectedHit?.end, selectedIdx])

  const clipDuration = Math.max(0.5, clipBounds.end - clipBounds.start)
  const activeClipPath = source === 'clean' && outputPath ? outputPath : moviePath

  // Load Wavesurfer clip whenever selected hit or A/B source changes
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
      height: 112,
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
      audioIndex: audioTrackIndex,
    })
    ws.load(url)
    wsRef.current = ws

    return () => {
      ws.destroy()
      wsRef.current = null
    }
  }, [activeClipPath, selectedIdx, source, audioTrackIndex, clipBounds.start, clipBounds.end])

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

  // Drag mute edges directly across the waveform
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

  const removeMute = useCallback(
    (idx: number) => {
      setMutes((prev) => {
        const next = prev.filter((_, i) => i !== idx)
        setSelectedIdx((cur) => Math.max(0, Math.min(cur, next.length - 1)))
        return next
      })
    },
    []
  )

  // Keyboard-first rapid review shortcuts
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
        updateEdge(e.shiftKey ? 'end' : 'start', (e.shiftKey ? selectedHit.end : selectedHit.start) - 0.025)
      } else if (e.key === ']' && selectedHit) {
        updateEdge(e.shiftKey ? 'end' : 'start', (e.shiftKey ? selectedHit.end : selectedHit.start) + 0.025)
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
        { movie: moviePath, audio_track_index: audioTrackIndex, query: searchQ.trim() }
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

  const selectQueueItem = (item: VerifyQueueItem) => {
    setMoviePath(item.movie)
    setOutputPath(item.output_file)
    setMutes(item.mutes || [])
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

  const leftPct = selectedHit ? Math.max(0, Math.min(100, ((selectedHit.start - clipBounds.start) / clipDuration) * 100)) : 0
  const rightPct = selectedHit ? Math.max(leftPct + 1, Math.min(100, ((selectedHit.end - clipBounds.start) / clipDuration) * 100)) : 0

  return (
    <div className="h-full grid grid-cols-1 xl:grid-cols-12 gap-4 p-5 overflow-y-auto">
      {/* Left: Hit List + Queue */}
      <div className="xl:col-span-4 flex flex-col gap-4 min-h-0">
        <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 flex flex-col gap-2.5 flex-1 min-h-[260px]">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Mute Hits ({mutes.length})
            </h3>
            {moviePath && (
              <span className="text-[10.5px] text-[var(--text-muted)] truncate max-w-[160px]" title={moviePath}>
                {basename(moviePath)}
              </span>
            )}
          </div>
          {mutes.length === 0 ? (
            <p className="text-xs text-[var(--text-muted)] italic py-6 text-center">
              No mutes loaded yet. Pick a movie from Recent Verifications below or search the transcript.
            </p>
          ) : (
            <div className="space-y-1 overflow-y-auto max-h-72 pr-1">
              {mutes.map((m, idx) => (
                <div
                  key={`${m.word}-${m.start}-${idx}`}
                  onClick={() => setSelectedIdx(idx)}
                  className={`flex items-center justify-between gap-2 px-3 py-2 rounded-lg text-xs cursor-pointer transition border ${
                    idx === selectedIdx
                      ? 'bg-[var(--accent)]/18 border-[var(--accent)] text-white'
                      : 'bg-[var(--bg-elevated)]/40 border-transparent hover:bg-[var(--bg-elevated)] text-[#d0d5df]'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="font-medium truncate">{m.word}</div>
                    <div className="text-[10.5px] text-[var(--text-muted)] tabular-nums">
                      {formatTime(m.start)} → {formatTime(m.end)} ({(m.end - m.start).toFixed(2)}s)
                    </div>
                  </div>
                  <button
                    onClick={(e) => {
                      e.stopPropagation()
                      removeMute(idx)
                    }}
                    className="p-1 text-[var(--text-muted)] hover:text-[var(--danger)] cursor-pointer"
                    title="Remove false positive"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-2.5">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Recent Verifications ({queue.length})
            </h3>
            <button onClick={refreshQueue} className="text-[11px] text-[var(--accent)] cursor-pointer">
              Refresh
            </button>
          </div>
          <div className="space-y-1.5 max-h-40 overflow-y-auto">
            {queue.length === 0 ? (
              <p className="text-[11px] text-[var(--text-muted)] italic">Completed movies appear here.</p>
            ) : (
              queue.map((it) => (
                <button
                  key={it.movie}
                  onClick={() => selectQueueItem(it)}
                  className="w-full text-left px-2.5 py-2 rounded-lg bg-[var(--bg-elevated)]/50 hover:bg-[var(--bg-elevated)] transition cursor-pointer flex items-center justify-between gap-2"
                >
                  <div className="min-w-0">
                    <div className="text-xs font-medium truncate">{basename(it.movie)}</div>
                    <div className="text-[10px] text-[var(--text-muted)]">
                      {it.mutes?.length || 0} mutes · {it.timestamp}
                    </div>
                  </div>
                  {it.approved && <CheckCircle2 className="w-4 h-4 text-[var(--success)] shrink-0" />}
                </button>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Right: Waveform Studio + Transcript Search */}
      <div className="xl:col-span-8 flex flex-col gap-4">
        <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div>
              <h2 className="text-sm font-semibold">
                {selectedHit ? `Reviewing "${selectedHit.word}"` : 'Verify Studio'}
              </h2>
              <p className="text-[11px] text-[var(--text-muted)]">
                Drag red edges to adjust boundaries · Keys: Space Play · Tab A/B · Enter Next · Delete Drop · [ / ] Nudge ±25ms
              </p>
            </div>

            <div className="inline-flex rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5 text-xs">
              <button
                onClick={() => setSource('clean')}
                className={`px-3 py-1 rounded-md font-medium transition cursor-pointer ${
                  source === 'clean' ? 'bg-[var(--accent)] text-white' : 'text-[var(--text-muted)]'
                }`}
              >
                Cleaned
              </button>
              <button
                onClick={() => setSource('orig')}
                className={`px-3 py-1 rounded-md font-medium transition cursor-pointer ${
                  source === 'orig' ? 'bg-[#f59e0b] text-black' : 'text-[var(--text-muted)]'
                }`}
              >
                Original
              </button>
            </div>
          </div>

          {/* Interactive Wavesurfer Container with Draggable Mute Region */}
          <div className="relative rounded-xl border border-[var(--border-subtle)] bg-[#0b0c10] p-3 select-none">
            <div ref={waveContainerRef} className="w-full min-h-[112px]" />
            {selectedHit && (
              <div ref={overlayRef} className="absolute inset-x-3 top-3 bottom-3 pointer-events-none">
                <div
                  className="absolute top-0 bottom-0 bg-[#ff453a]/25 border-x-2 border-[#ff453a]"
                  style={{ left: `${leftPct}%`, width: `${Math.max(1, rightPct - leftPct)}%` }}
                >
                  <div
                    onMouseDown={(e) => {
                      e.stopPropagation()
                      draggingRef.current = 'start'
                    }}
                    title="Drag start boundary"
                    className="pointer-events-auto absolute -left-2 top-0 bottom-0 w-4 cursor-ew-resize flex items-center justify-center"
                  >
                    <div className="w-1 h-8 rounded bg-[#ff453a]" />
                  </div>
                  <div
                    onMouseDown={(e) => {
                      e.stopPropagation()
                      draggingRef.current = 'end'
                    }}
                    title="Drag end boundary"
                    className="pointer-events-auto absolute -right-2 top-0 bottom-0 w-4 cursor-ew-resize flex items-center justify-center"
                  >
                    <div className="w-1 h-8 rounded bg-[#ff453a]" />
                  </div>
                </div>
              </div>
            )}
            {waveLoading && (
              <div className="absolute inset-0 flex items-center justify-center bg-black/55 rounded-xl text-xs text-[var(--text-muted)]">
                Extracting preview clip...
              </div>
            )}
            {!selectedHit && (
              <div className="absolute inset-0 flex items-center justify-center text-xs text-[var(--text-muted)]">
                Select a mute hit to inspect its waveform
              </div>
            )}
          </div>

          {/* Transport + Boundary Fine-Tune */}
          <div className="flex items-center justify-between flex-wrap gap-3">
            <div className="flex items-center gap-2">
              <button
                onClick={() => setSelectedIdx((i) => Math.max(0, i - 1))}
                disabled={selectedIdx <= 0}
                className="p-2 rounded-lg bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] disabled:opacity-40 cursor-pointer"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <button
                onClick={() => wsRef.current?.playPause()}
                disabled={!selectedHit}
                className="flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold bg-[var(--accent)] text-white disabled:opacity-40 cursor-pointer"
              >
                {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                {playing ? 'Pause' : 'Play Clip'}
              </button>
              <button
                onClick={() => setSelectedIdx((i) => Math.min(mutes.length - 1, i + 1))}
                disabled={selectedIdx >= mutes.length - 1}
                className="p-2 rounded-lg bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] disabled:opacity-40 cursor-pointer"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>

            {selectedHit && (
              <div className="flex items-center gap-2 text-xs">
                <span className="text-[var(--text-muted)]">Start:</span>
                <input
                  type="number"
                  step={0.025}
                  value={selectedHit.start}
                  onChange={(e) => updateEdge('start', Number(e.target.value))}
                  className="w-24 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2 py-1 text-xs tabular-nums"
                />
                <span className="text-[var(--text-muted)]">End:</span>
                <input
                  type="number"
                  step={0.025}
                  value={selectedHit.end}
                  onChange={(e) => updateEdge('end', Number(e.target.value))}
                  className="w-24 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2 py-1 text-xs tabular-nums"
                />
              </div>
            )}

            <div className="flex items-center gap-2">
              <button
                disabled={!moviePath}
                onClick={() => approveItem(moviePath)}
                className="flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] disabled:opacity-40 cursor-pointer"
              >
                <CheckCircle2 className="w-3.5 h-3.5 text-[var(--success)]" />
                Approve
              </button>
              <button
                disabled={!moviePath || mutes.length === 0}
                onClick={() => onReapplyMutes(moviePath, mutes)}
                className="flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold bg-[var(--success)] text-black hover:brightness-110 disabled:opacity-40 cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Re-Apply Mutes
              </button>
            </div>
          </div>
        </div>

        {/* Full Movie Transcript Search + Manual Mute */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)] flex items-center gap-1.5">
              <Search className="w-3.5 h-3.5 text-[var(--accent)]" />
              Search Full Transcript
            </h3>
            <div className="flex gap-2">
              <input
                value={searchQ}
                onChange={(e) => setSearchQ(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && runTranscriptSearch()}
                placeholder="Type any word or phrase..."
                className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5 text-xs focus:outline-none focus:border-[var(--accent)]"
              />
              <button
                disabled={!moviePath || searching}
                onClick={runTranscriptSearch}
                className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-[var(--accent)] text-white disabled:opacity-40 cursor-pointer"
              >
                {searching ? '...' : 'Find'}
              </button>
            </div>
            <div className="space-y-1.5 max-h-40 overflow-y-auto">
              {searchHits.map((h, i) => (
                <div
                  key={`${h.start}-${i}`}
                  className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)]/60 text-[11px]"
                >
                  <div className="min-w-0">
                    <div className="text-[var(--text-muted)] tabular-nums">{formatTime(h.start)}</div>
                    <div className="truncate">"{h.context}"</div>
                  </div>
                  <button
                    onClick={() => addMuteHit({ word: h.word, start: Math.max(0, h.start - 0.1), end: h.end + 0.15 })}
                    className="p-1.5 rounded bg-[var(--accent)]/20 text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white cursor-pointer shrink-0"
                    title="Add to mute list"
                  >
                    <Plus className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)] flex items-center gap-1.5">
              <Volume2 className="w-3.5 h-3.5 text-[var(--success)]" />
              Add Manual Mute
            </h3>
            <div className="space-y-2">
              <input
                value={manualWord}
                onChange={(e) => setManualWord(e.target.value)}
                placeholder="Label (e.g. Custom mute)"
                className="w-full rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5 text-xs"
              />
              <div className="grid grid-cols-2 gap-2">
                <input
                  type="number"
                  step={0.1}
                  value={manualStart}
                  onChange={(e) => setManualStart(e.target.value)}
                  placeholder="Start (s)"
                  className="rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5 text-xs tabular-nums"
                />
                <input
                  type="number"
                  step={0.1}
                  value={manualEnd}
                  onChange={(e) => setManualEnd(e.target.value)}
                  placeholder="End (s)"
                  className="rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5 text-xs tabular-nums"
                />
              </div>
              <button
                onClick={() => {
                  const s = parseFloat(manualStart)
                  const en = parseFloat(manualEnd)
                  if (Number.isNaN(s) || Number.isNaN(en) || en <= s) {
                    onToast('End time must be greater than start time.', 'error')
                    return
                  }
                  addMuteHit({ word: manualWord.trim() || 'manual', start: s, end: en })
                }}
                className="w-full flex items-center justify-center gap-1.5 py-2 rounded-lg text-xs font-semibold bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
                Add Timestamp Range
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
