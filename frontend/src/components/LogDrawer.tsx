import { useEffect, useMemo, useRef, useState } from 'react'
import { ChevronDown, ChevronUp, Copy, Maximize2, Minimize2, Terminal, Trash2 } from 'lucide-react'

interface LogDrawerProps {
  logs: string[]
  open: boolean
  onToggle: () => void
  onClear: () => void
  busy: boolean
  statusText: string
}

type LogFilter = 'all' | 'hits' | 'issues'

export function LogDrawer({ logs, open, onToggle, onClear, busy, statusText }: LogDrawerProps) {
  const endRef = useRef<HTMLDivElement>(null)
  const [tall, setTall] = useState(false)
  const [filter, setFilter] = useState<LogFilter>('all')

  const filteredLogs = useMemo(() => {
    if (filter === 'all') return logs
    if (filter === 'hits') {
      return logs.filter(
        (l) =>
          l.startsWith('FOUND:') ||
          l.startsWith('FUZZY MATCH:') ||
          l.startsWith('SUBTITLE CROSS-CHECK HIT:')
      )
    }
    return logs.filter(
      (l) =>
        l.startsWith('ERROR') ||
        l.startsWith('WARNING') ||
        l.includes('FAILED') ||
        l.includes('Traceback')
    )
  }, [logs, filter])

  const issueCount = useMemo(
    () =>
      logs.filter(
        (l) =>
          l.startsWith('ERROR') ||
          l.startsWith('WARNING') ||
          l.includes('FAILED') ||
          l.includes('Traceback')
      ).length,
    [logs]
  )

  useEffect(() => {
    if (open) {
      endRef.current?.scrollIntoView({ behavior: 'auto' })
    }
  }, [filteredLogs.length, open])

  const copyLogs = () => {
    navigator.clipboard
      ?.writeText(filteredLogs.join('\n'))
      .catch((err) => console.warn('Failed to copy logs:', err))
  }

  return (
    <div className="border-t border-[var(--border-subtle)] bg-[var(--bg-surface)] shrink-0">
      <div className="flex items-center justify-between px-5 h-10 select-none gap-3">
        <button
          type="button"
          onClick={onToggle}
          className="flex items-center gap-2.5 text-[13px] text-[var(--text-muted)] hover:text-[var(--text-primary)] transition cursor-pointer min-w-0"
        >
          <Terminal className="w-4 h-4 text-[var(--accent)] shrink-0" />
          <span className="font-semibold text-[var(--text-primary)]">Console Log</span>
          <span className="px-2 py-0.5 rounded-full bg-[var(--bg-elevated)] text-[11px] font-medium tabular-nums">
            {logs.length}
          </span>
          {issueCount > 0 && (
            <span className="px-2 py-0.5 rounded-full bg-[var(--warning)]/15 text-[var(--warning)] text-[11px] font-medium tabular-nums">
              {issueCount} {issueCount === 1 ? 'issue' : 'issues'}
            </span>
          )}
          {busy && (
            <span className="flex items-center gap-1.5 text-xs text-[var(--accent)] truncate">
              <span className="w-2 h-2 rounded-full bg-[var(--accent)] animate-pulse shrink-0" />
              <span className="truncate">{statusText}</span>
            </span>
          )}
          {!open && logs.length > 0 && !busy && (
            <span className="text-xs truncate max-w-[460px] opacity-75">
              {logs[logs.length - 1]}
            </span>
          )}
        </button>

        <div className="flex items-center gap-1.5 shrink-0">
          {open && (
            <>
              <div className="inline-flex items-center rounded-lg bg-[var(--bg-elevated)] p-0.5 border border-[var(--border-subtle)] mr-1.5">
                {(
                  [
                    ['all', 'All'],
                    ['hits', 'Hits'],
                    ['issues', 'Errors/Warn'],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    type="button"
                    key={id}
                    onClick={() => setFilter(id)}
                    className={`px-2.5 py-0.5 rounded-md text-[11px] font-medium transition cursor-pointer ${
                      filter === id
                        ? 'bg-[var(--accent)] text-white'
                        : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => setTall((t) => !t)}
                title={tall ? 'Compact height' : 'Tall height'}
                aria-label={tall ? 'Compact log height' : 'Expand log height'}
                className="p-1.5 rounded-lg hover:bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-white transition cursor-pointer"
              >
                {tall ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
              </button>
              <button
                type="button"
                onClick={copyLogs}
                title="Copy visible logs"
                aria-label="Copy visible logs"
                className="p-1.5 rounded-lg hover:bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-white transition cursor-pointer"
              >
                <Copy className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={onClear}
                title="Clear log buffer"
                aria-label="Clear log buffer"
                className="p-1.5 rounded-lg hover:bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-white transition cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </>
          )}
          <button
            type="button"
            onClick={onToggle}
            title={open ? 'Collapse log' : 'Expand log'}
            aria-label={open ? 'Collapse console log' : 'Expand console log'}
            className="p-1.5 rounded-lg hover:bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-white transition cursor-pointer"
          >
            {open ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {open && (
        <div
          className={`${
            tall ? 'h-80' : 'h-48'
          } transition-[height] duration-200 overflow-y-auto px-5 py-2.5 font-mono text-xs leading-relaxed border-t border-[var(--border-subtle)]/80 bg-[#090a0e]`}
        >
          {filteredLogs.length === 0 ? (
            <p className="text-[var(--text-muted)] py-5 italic text-center">
              {logs.length === 0 ? 'No log output yet.' : 'No lines match this filter.'}
            </p>
          ) : (
            filteredLogs.map((line, i) => {
              const color =
                line.startsWith('ERROR') || line.includes('FAILED') || line.includes('Traceback')
                  ? 'text-[#ff6961]'
                  : line.startsWith('WARNING')
                    ? 'text-[#ffd60a]'
                    : line.startsWith('Success!') || line.startsWith('PASS:')
                      ? 'text-[#30d158]'
                      : line.startsWith('FOUND:') ||
                          line.startsWith('FUZZY MATCH:') ||
                          line.startsWith('SUBTITLE CROSS-CHECK HIT:')
                        ? 'text-[#64d2ff]'
                        : 'text-[#c7ccd6]'
              return (
                <div key={i} className={`whitespace-pre-wrap break-words ${color}`}>
                  {line}
                </div>
              )
            })
          )}
          <div ref={endRef} />
        </div>
      )}
    </div>
  )
}
