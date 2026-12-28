import { useState } from 'react'
import { CheckCircle2, Film, FolderPlus, RotateCcw, Search, Sparkles, Trash2, Tv } from 'lucide-react'
import { PageHeader } from '../components/PageHeader'
import { Toggle } from '../components/Toggle'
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
      const res = await api.post<{
        items: { path: string; proposed: string; folder_name: string }[]
      }>('/api/renamer/preview', payload)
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
    const picked = await nativePickFiles('Select Media Files to Rename', [
      'Video Files (*.mkv;*.mp4;*.avi;*.mov;*.m4v;*.ts)',
      'Subtitles (*.srt;*.vtt;*.ass)',
      'All Files (*.*)',
    ])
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
      const res = await api.post<{
        matches: { path: string; proposed: string; folder_name: string }[]
      }>('/api/renamer/auto-match', { files: rows.map((r) => r.path), is_movie: true })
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
      .map((r) => ({
        src: r.path,
        dst_name: r.proposed.trim(),
        folder_name: r.folder_name || null,
      }))
    if (items.length === 0) return onToast('No files have a proposed new name yet.', 'info')
    setBusy(true)
    try {
      const res = await api.post<{
        renamed: { old: string; new: string }[]
        errors: any[]
        can_undo: boolean
      }>('/api/renamer/apply', { items, create_subfolders: createSubfolders })
      setCanUndo(Boolean(res.can_undo))
      const renamedMap = new Map(res.renamed.map((x) => [x.old, x.new]))
      setRows((prev) =>
        prev.map((r) =>
          renamedMap.has(r.path) ? { ...r, path: renamedMap.get(r.path)!, status: 'Renamed' } : r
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
      setRows((prev) =>
        prev.map((r) => (map.has(r.path) ? { ...r, path: map.get(r.path)!, status: 'Restored' } : r))
      )
      onToast(`Restored ${res.restored.length} original filename(s).`, 'success')
    } catch (err: any) {
      onToast(err.message, 'error')
    }
  }

  const readyCount = rows.filter((r) => r.proposed.trim()).length

  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-[1440px] mx-auto w-full flex flex-col gap-5 p-6">
        <PageHeader
          title="Smart Renamer"
          subtitle="Organize movies and TV episodes into Plex/Jellyfin naming conventions"
          actions={
            <>
              {canUndo && (
                <button
                  type="button"
                  onClick={undoRename}
                  className="h-10 px-4 inline-flex items-center gap-2 rounded-xl text-sm font-medium bg-[var(--warning)]/15 border border-[var(--warning)]/40 text-[var(--warning)] hover:bg-[var(--warning)]/25 cursor-pointer"
                >
                  <RotateCcw className="w-4 h-4" />
                  Undo Last Rename
                </button>
              )}
              <button
                type="button"
                disabled={busy || readyCount === 0}
                onClick={applyRenames}
                className="h-10 px-5 rounded-xl text-sm font-semibold bg-[var(--success)] text-black hover:brightness-110 disabled:opacity-40 cursor-pointer"
              >
                Apply Renames{readyCount > 0 ? ` (${readyCount})` : ''}
              </button>
            </>
          }
        />

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* Left: Search & Poster Matches */}
          <div className="lg:col-span-5 flex flex-col gap-4 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
            <div className="inline-flex rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] p-1 gap-1">
              <button
                type="button"
                onClick={() => {
                  setIsMovie(true)
                  setResults([])
                  setSelected(null)
                }}
                className={`flex-1 h-9 flex items-center justify-center gap-2 rounded-lg text-xs font-semibold transition cursor-pointer ${
                  isMovie ? 'bg-[var(--accent)] text-white shadow-sm' : 'text-[var(--text-muted)] hover:text-white'
                }`}
              >
                <Film className="w-3.5 h-3.5" /> Movies
              </button>
              <button
                type="button"
                onClick={() => {
                  setIsMovie(false)
                  setResults([])
                  setSelected(null)
                }}
                className={`flex-1 h-9 flex items-center justify-center gap-2 rounded-lg text-xs font-semibold transition cursor-pointer ${
                  !isMovie ? 'bg-[var(--accent)] text-white shadow-sm' : 'text-[var(--text-muted)] hover:text-white'
                }`}
              >
                <Tv className="w-3.5 h-3.5" /> TV Shows
              </button>
            </div>

            <div className="flex gap-2">
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && doSearch()}
                placeholder={isMovie ? 'Search movie title...' : 'Search TV show title...'}
                className="flex-1 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3.5 text-sm"
              />
              {!isMovie && (
                <input
                  type="number"
                  min={1}
                  value={season}
                  onChange={(e) => setSeason(e.target.value)}
                  placeholder="S#"
                  className="w-16 h-10 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 text-sm tabular-nums"
                />
              )}
              <button
                type="button"
                disabled={busy}
                onClick={doSearch}
                aria-label="Search titles"
                className="h-10 w-11 inline-flex items-center justify-center rounded-xl bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] disabled:opacity-50 cursor-pointer"
                title="Search"
              >
                <Search className="w-4 h-4" />
              </button>
            </div>

            <div className="space-y-2 overflow-y-auto max-h-[480px] pr-1">
              {results.length === 0 ? (
                <p className="text-sm text-[var(--text-muted)] italic py-12 text-center border border-dashed border-[var(--border-subtle)] rounded-xl">
                  Search {isMovie ? 'a movie' : 'a TV show'} to generate Plex/Jellyfin filenames.
                </p>
              ) : (
                results.map((r, i) => {
                  const active = selected?.name === r.name && selected?.year === r.year
                  return (
                    <button
                      type="button"
                      key={`${r.id}-${i}`}
                      onClick={() => pickShowOrMovie(r)}
                      className={`w-full flex items-center gap-3.5 p-2.5 rounded-xl border text-left transition cursor-pointer ${
                        active
                          ? 'border-[var(--accent)] bg-[var(--accent)]/12 shadow-sm'
                          : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/45 hover:bg-[var(--bg-hover)] hover:border-[var(--border-strong)]'
                      }`}
                    >
                      {r.poster ? (
                        <img
                          src={r.poster}
                          alt=""
                          className="w-11 h-16 rounded-lg object-cover shrink-0 bg-black/40 shadow"
                        />
                      ) : (
                        <div className="w-11 h-16 rounded-lg bg-[var(--bg-elevated)] shrink-0 flex items-center justify-center text-[var(--text-muted)]">
                          {isMovie ? <Film className="w-5 h-5" /> : <Tv className="w-5 h-5" />}
                        </div>
                      )}
                      <div className="min-w-0 flex-1">
                        <div className="text-sm font-semibold truncate">{r.name}</div>
                        <div className="text-xs text-[var(--text-muted)] mt-0.5">
                          {r.year || 'Unknown year'}
                          {r.id ? ` · ${r.id}` : ''}
                        </div>
                      </div>
                      {active && <CheckCircle2 className="w-5 h-5 text-[var(--accent)] shrink-0" />}
                    </button>
                  )
                })
              )}
            </div>
          </div>

          {/* Right: File Preview & Rename Table */}
          <div className="lg:col-span-7 flex flex-col gap-4 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <h2 className="text-sm font-semibold">Files to Rename ({rows.length})</h2>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={addFiles}
                  className="h-9 px-4 flex items-center gap-1.5 rounded-xl text-xs font-semibold bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] cursor-pointer"
                >
                  <FolderPlus className="w-3.5 h-3.5" /> Add Files
                </button>
                {isMovie && (
                  <button
                    type="button"
                    disabled={busy || rows.length === 0}
                    onClick={autoMatchMovies}
                    className="h-9 px-3.5 flex items-center gap-1.5 rounded-xl text-xs font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] disabled:opacity-40 cursor-pointer"
                  >
                    <Sparkles className="w-3.5 h-3.5 text-[#c084fc]" /> Auto-Match
                  </button>
                )}
                {rows.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setRows([])}
                    title="Clear file list"
                    className="h-9 w-9 inline-flex items-center justify-center rounded-xl text-[var(--text-muted)] hover:bg-[var(--danger)]/15 hover:text-[var(--danger)] cursor-pointer"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                )}
              </div>
            </div>

            <div className="rounded-xl border border-[var(--border-subtle)] overflow-hidden">
              <div className="overflow-y-auto max-h-[430px]">
                <table className="w-full text-[13px] text-left">
                  <thead className="bg-[var(--bg-elevated)] text-[var(--text-muted)] text-xs sticky top-0">
                    <tr>
                      <th className="px-3.5 py-2.5">Current</th>
                      <th className="px-3.5 py-2.5">Proposed Name</th>
                      <th className="px-3.5 py-2.5 w-24">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]">
                    {rows.length === 0 ? (
                      <tr>
                        <td colSpan={3} className="px-4 py-14 text-center text-[var(--text-muted)] italic">
                          Add media files to preview Plex/Jellyfin filenames.
                        </td>
                      </tr>
                    ) : (
                      rows.map((r, i) => (
                        <tr key={`${r.path}-${i}`} className="hover:bg-white/[0.03]">
                          <td
                            className="px-3.5 py-2.5 truncate max-w-[200px] text-[var(--text-muted)]"
                            title={r.path}
                          >
                            {basename(r.path)}
                          </td>
                          <td className="px-3.5 py-2">
                            <input
                              type="text"
                              value={r.proposed}
                              onChange={(e) =>
                                setRows((p) =>
                                  p.map((x, idx) =>
                                    idx === i ? { ...x, proposed: e.target.value } : x
                                  )
                                )
                              }
                              className="w-full h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-2.5 text-[13px] text-white"
                              placeholder="Select match or edit manually..."
                            />
                          </td>
                          <td className="px-3.5 py-2.5 text-xs">
                            <span
                              className={
                                r.status === 'Renamed' || r.status === 'Matched'
                                  ? 'text-[var(--success)] font-medium'
                                  : r.status === 'Restored'
                                    ? 'text-[var(--warning)] font-medium'
                                    : 'text-[var(--text-muted)]'
                              }
                            >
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

            <div className="pt-2 border-t border-[var(--border-subtle)]">
              <Toggle
                checked={createSubfolders}
                onChange={setCreateSubfolders}
                label="Organize into subfolders"
                description="Moves each renamed file into a Plex-style Title (Year)/ folder"
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
