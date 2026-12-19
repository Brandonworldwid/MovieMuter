import { useState } from 'react'
import { CheckCircle2, Film, FolderPlus, RotateCcw, Search, Sparkles, Trash2, Tv } from 'lucide-react'
import { api, basename, nativePickFiles } from '../lib/api'
import type { RenamerSearchResult } from '../lib/types'

interface RenamerPageProps {
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void
}

interface RenamerRow {
  path: string
  proposed: string
  folder_name: string
  status: string
}

export function RenamerPage({ onToast }: RenamerPageProps) {
  const [isMovie, setIsMovie] = useState(true)
  const [query, setQuery] = useState('')
  const [season, setSeason] = useState<string>('')
  const [results, setResults] = useState<RenamerSearchResult[]>([])
  const [selected, setSelected] = useState<RenamerSearchResult | null>(null)
  const [episodesMap, setEpisodesMap] = useState<Record<string, any> | null>(null)
  const [rows, setRows] = useState<RenamerRow[]>([])
  const [createSubfolders, setCreateSubfolders] = useState(false)
  const [canUndo, setCanUndo] = useState(false)
  const [busy, setBusy] = useState(false)

  const doSearch = async () => {
    if (!query.trim()) return
    setBusy(true)
    try {
      const res = await api.post<{ results: RenamerSearchResult[] }>('/api/renamer/search', {
        query: query.trim(),
        is_movie: isMovie,
      })
      setResults(res.results || [])
      if ((res.results || []).length === 0) onToast('No matches found.', 'info')
    } catch (err: any) {
      onToast(err.message, 'error')
    } finally {
      setBusy(false)
    }
  }

  const pickShowOrMovie = async (item: RenamerSearchResult) => {
    setSelected(item)
    let epMap = episodesMap
    if (!isMovie && item.id) {
      try {
        const res = await api.post<{ episodes: Record<string, any> }>('/api/renamer/episodes', {
          show_id: Number(item.id),
        })
        epMap = res.episodes || null
        setEpisodesMap(epMap)
      } catch {
        epMap = null
      }
    }
    if (rows.length > 0) {
      await previewForSelection(rows.map((r) => r.path), item, epMap)
    }
  }

  const previewForSelection = async (
    paths: string[],
    item: RenamerSearchResult,
    epMap: Record<string, any> | null
  ) => {
    try {
      const payload = paths.map((p) => ({
        path: p,
        show_info: item,
        episodes_map: isMovie ? null : epMap,
        target_season: season ? Number(season) : null,
        is_movie: isMovie,
      }))
      const res = await api.post<{ items: { path: string; proposed: string; folder_name: string }[] }>(
        '/api/renamer/preview',
        payload
      )
      setRows(
        (res.items || []).map((x) => ({
          path: x.path,
          proposed: x.proposed,
          folder_name: x.folder_name,
          status: x.proposed ? 'Ready' : 'No match',
        }))
      )
    } catch (err: any) {
      onToast(err.message, 'error')
    }
  }

  const addFiles = async () => {
    const picked = await nativePickFiles(
      'Select Media Files to Rename',
      ['Video Files (*.mkv;*.mp4;*.avi;*.mov;*.m4v;*.ts)', 'Subtitles (*.srt;*.vtt;*.ass)', 'All Files (*.*)']
    )
    if (!picked.length) return
    const merged = Array.from(new Set([...rows.map((r) => r.path), ...picked]))
    if (selected) {
      await previewForSelection(merged, selected, episodesMap)
    } else {
      setRows(merged.map((p) => ({ path: p, proposed: '', folder_name: '', status: 'Pending' })))
    }
  }

  const autoMatchMovies = async () => {
    if (!isMovie || rows.length === 0) return
    setBusy(true)
    try {
      const res = await api.post<{ matches: { path: string; proposed: string; folder_name: string }[] }>(
        '/api/renamer/auto-match',
        { files: rows.map((r) => r.path), is_movie: true }
      )
      setRows(
        (res.matches || []).map((m) => ({
          path: m.path,
          proposed: m.proposed,
          folder_name: m.folder_name,
          status: m.proposed ? 'Matched' : 'No match',
        }))
      )
      onToast('Auto-match complete — review proposed names before applying.', 'success')
    } catch (err: any) {
      onToast(err.message, 'error')
    } finally {
      setBusy(false)
    }
  }

  const applyRenames = async () => {
    const items = rows
      .filter((r) => r.proposed.trim())
      .map((r) => ({ src: r.path, dst_name: r.proposed.trim(), folder_name: r.folder_name || null }))
    if (items.length === 0) return onToast('No files have a proposed new name yet.', 'info')
    setBusy(true)
    try {
      const res = await api.post<{ renamed: { old: string; new: string }[]; errors: any[]; can_undo: boolean }>(
        '/api/renamer/apply',
        { items, create_subfolders: createSubfolders }
      )
      setCanUndo(Boolean(res.can_undo))
      const renamedMap = new Map(res.renamed.map((x) => [x.old, x.new]))
      setRows((prev) =>
        prev.map((r) =>
          renamedMap.has(r.path)
            ? { ...r, path: renamedMap.get(r.path)!, status: 'Renamed' }
            : r
        )
      )
      onToast(
        `Renamed ${res.renamed.length} file(s)${res.errors.length ? `, ${res.errors.length} error(s)` : ''}.`,
        res.errors.length ? 'info' : 'success'
      )
    } catch (err: any) {
      onToast(err.message, 'error')
    } finally {
      setBusy(false)
    }
  }

  const undoRename = async () => {
    try {
      const res = await api.post<{ restored: { from: string; to: string }[] }>('/api/renamer/undo')
      setCanUndo(false)
      const map = new Map(res.restored.map((x) => [x.from, x.to]))
      setRows((prev) => prev.map((r) => (map.has(r.path) ? { ...r, path: map.get(r.path)!, status: 'Restored' } : r)))
      onToast(`Restored ${res.restored.length} original filename(s).`, 'success')
    } catch (err: any) {
      onToast(err.message, 'error')
    }
  }

  return (
    <div className="h-full grid grid-cols-1 xl:grid-cols-12 gap-4 p-5 overflow-y-auto">
      {/* Left: Search & Matches */}
      <div className="xl:col-span-5 flex flex-col gap-3 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
        <div className="inline-flex rounded-xl bg-[var(--bg-elevated)] p-1 gap-1">
          <button
            onClick={() => { setIsMovie(true); setResults([]); setSelected(null) }}
            className={`flex-1 flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-semibold cursor-pointer ${
              isMovie ? 'bg-[var(--accent)] text-white' : 'text-[var(--text-muted)]'
            }`}
          >
            <Film className="w-3.5 h-3.5" /> Movies
          </button>
          <button
            onClick={() => { setIsMovie(false); setResults([]); setSelected(null) }}
            className={`flex-1 flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-semibold cursor-pointer ${
              !isMovie ? 'bg-[var(--accent)] text-white' : 'text-[var(--text-muted)]'
            }`}
          >
            <Tv className="w-3.5 h-3.5" /> TV Shows
          </button>
        </div>

        <div className="flex gap-2">
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && doSearch()}
            placeholder={isMovie ? 'Search movie title...' : 'Search TV show title...'}
            className="flex-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-2 text-xs focus:outline-none focus:border-[var(--accent)]"
          />
          {!isMovie && (
            <input
              type="number"
              min={1}
              value={season}
              onChange={(e) => setSeason(e.target.value)}
              placeholder="S#"
              className="w-16 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2 py-2 text-xs"
            />
          )}
          <button
            disabled={busy}
            onClick={doSearch}
            className="px-3 py-2 rounded-lg text-xs font-semibold bg-[var(--accent)] text-white cursor-pointer"
          >
            <Search className="w-4 h-4" />
          </button>
        </div>

        <div className="space-y-1.5 overflow-y-auto max-h-[420px] pr-1">
          {results.length === 0 ? (
            <p className="text-xs text-[var(--text-muted)] italic py-8 text-center">
              Search {isMovie ? 'a movie' : 'a TV show'} to generate Plex/Jellyfin filenames.
            </p>
          ) : (
            results.map((r, i) => {
              const active = selected?.name === r.name && selected?.year === r.year
              return (
                <button
                  key={`${r.id}-${i}`}
                  onClick={() => pickShowOrMovie(r)}
                  className={`w-full flex items-center gap-3 p-2 rounded-xl border text-left transition cursor-pointer ${
                    active
                      ? 'border-[var(--accent)] bg-[var(--accent)]/12'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 hover:bg-[var(--bg-elevated)]'
                  }`}
                >
                  {r.poster ? (
                    <img src={r.poster} alt="" className="w-9 h-12 rounded-md object-cover shrink-0 bg-black/40" />
                  ) : (
                    <div className="w-9 h-12 rounded-md bg-[var(--bg-elevated)] shrink-0" />
                  )}
                  <div className="min-w-0 flex-1">
                    <div className="text-xs font-semibold truncate">{r.name}</div>
                    <div className="text-[11px] text-[var(--text-muted)]">
                      {r.year || 'Unknown year'}{r.id ? ` · ${r.id}` : ''}
                    </div>
                  </div>
                  {active && <CheckCircle2 className="w-4 h-4 text-[var(--accent)] shrink-0" />}
                </button>
              )
            })
          )}
        </div>
      </div>

      {/* Right: File Preview & Rename */}
      <div className="xl:col-span-7 flex flex-col gap-3 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            Files to Rename ({rows.length})
          </h3>
          <div className="flex items-center gap-2">
            <button onClick={addFiles} className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-[var(--accent)] text-white cursor-pointer">
              <FolderPlus className="w-3.5 h-3.5" /> Add Files
            </button>
            {isMovie && (
              <button
                disabled={busy || rows.length === 0}
                onClick={autoMatchMovies}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-[var(--bg-elevated)] hover:bg-[#2a2f3a] disabled:opacity-40 cursor-pointer"
              >
                <Sparkles className="w-3.5 h-3.5 text-[#c084fc]" /> Auto-Match
              </button>
            )}
            {canUndo && (
              <button
                onClick={undoRename}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-[var(--warning)]/20 text-[var(--warning)] cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Undo Last Rename
              </button>
            )}
            {rows.length > 0 && (
              <button onClick={() => setRows([])} className="p-1.5 rounded-lg text-[var(--text-muted)] hover:text-[var(--danger)] cursor-pointer">
                <Trash2 className="w-4 h-4" />
              </button>
            )}
          </div>
        </div>

        <div className="rounded-xl border border-[var(--border-subtle)] overflow-hidden flex-1 min-h-[280px]">
          <div className="overflow-y-auto max-h-[380px]">
            <table className="w-full text-xs text-left">
              <thead className="bg-[var(--bg-elevated)] text-[var(--text-muted)] sticky top-0">
                <tr>
                  <th className="px-3 py-2">Current</th>
                  <th className="px-3 py-2">Proposed Name</th>
                  <th className="px-3 py-2 w-24">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {rows.length === 0 ? (
                  <tr>
                    <td colSpan={3} className="px-3 py-10 text-center text-[var(--text-muted)] italic">
                      Add media files to preview Plex/Jellyfin names.
                    </td>
                  </tr>
                ) : (
                  rows.map((r, i) => (
                    <tr key={`${r.path}-${i}`} className="hover:bg-white/5">
                      <td className="px-3 py-2 truncate max-w-[200px] text-[var(--text-muted)]" title={r.path}>
                        {basename(r.path)}
                      </td>
                      <td className="px-3 py-1.5">
                        <input
                          value={r.proposed}
                          onChange={(e) => setRows((p) => p.map((x, idx) => (idx === i ? { ...x, proposed: e.target.value } : x)))}
                          className="w-full rounded bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2 py-1 text-xs text-white"
                          placeholder="Select match or edit manually..."
                        />
                      </td>
                      <td className="px-3 py-2 text-[11px]">
                        <span className={r.status === 'Renamed' ? 'text-[var(--success)]' : 'text-[var(--text-muted)]'}>
                          {r.status}
                        </span>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="flex items-center justify-between pt-1">
          <label className="flex items-center gap-2 text-xs cursor-pointer">
            <input
              type="checkbox"
              checked={createSubfolders}
              onChange={(e) => setCreateSubfolders(e.target.checked)}
            />
            Organize into subfolders (`Title (Year)/`)
          </label>
          <button
            disabled={busy || rows.filter((r) => r.proposed.trim()).length === 0}
            onClick={applyRenames}
            className="px-5 py-2 rounded-xl text-xs font-semibold bg-[var(--success)] text-black hover:brightness-110 disabled:opacity-40 cursor-pointer"
          >
            Apply Renames
          </button>
        </div>
      </div>
    </div>
  )
}
