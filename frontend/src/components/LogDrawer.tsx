import { useEffect, useRef } from 'react'
import { ChevronDown, ChevronUp, Copy, Terminal, Trash2 } from 'lucide-react'

interface LogDrawerProps {
  logs: string[]
  open: boolean
  onToggle: () => void
  onClear: () => void
  busy: boolean
  statusText: string
}

export function LogDrawer({ logs, open, onToggle, onClear, busy, statusText }: LogDrawerProps) {
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (open) {
      endRef.current?.scrollIntoView({ behavior: 'auto' })
    }
  }, [logs.length, open])

  const copyLogs = () => {
    navigator.clipboard?.writeText(logs.join('\n')).catch(() => {})
  }

  return (
    <div className="border-t border-[var(--border-subtle)] bg-[var(--bg-surface)] shrink-0">
      <div className="flex items-center justify-between px-4 h-9 select-none">
        <button
          onClick={onToggle}
          className="flex items-center gap-2 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] transition cursor-pointer"
        >
          <Terminal className="w-3.5 h-3.5 text-[var(--accent)]" />
          <span className="font-medium text-[var(--text-primary)]">Console Log</span>
          <span className="px-1.5 py-0.5 rounded bg-[var(--bg-elevated)] text-[10px] tabular-nums">
            {logs.length}
          </span>
          {busy && (
            <span className="flex items-center gap-1.5 text-[11px] text-[var(--accent)]">
              <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent)] animate-pulse" />
              {statusText}
            </span>
          )}
          {!open && logs.length > 0 && !busy && (
            <span className="text-[11px] truncate max-w-[420px] opacity-75">
              {logs[logs.length - 1]}
            </span>
          )}
        </button>

        <div className="flex items-center gap-1">
          {open && (
            <>
              <button
                onClick={copyLogs}
                title="Copy logs"
                className="p-1 rounded hover:bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-white transition cursor-pointer"
              >
                <Copy className="w-3.5 h-3.5" />
              </button>
              <button
                onClick={onClear}
                title="Clear log buffer"
                className="p-1 rounded hover:bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-white transition cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </>
          )}
          <button
            onClick={onToggle}
            title={open ? 'Collapse log' : 'Expand log'}
            className="p-1 rounded hover:bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-white transition cursor-pointer"
          >
            {open ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {open && (
        <div className="h-44 overflow-y-auto px-4 pb-3 font-mono text-[11.5px] leading-relaxed border-t border-[var(--border-subtle)]/70 bg-[#0b0c0f]">
          {logs.length === 0 ? (
            <p className="text-[var(--text-muted)] py-4 italic">No log output yet.</p>
          ) : (
            logs.map((line, i) => {
              const color =
                line.startsWith('ERROR') || line.includes('FAILED') || line.includes('Traceback')
                  ? 'text-[#ff6961]'
                  : line.startsWith('WARNING')
                    ? 'text-[#ffd60a]'
                    : line.startsWith('Success!') || line.startsWith('PASS:')
                      ? 'text-[#30d158]'
                      : line.startsWith('FOUND:') || line.startsWith('FUZZY MATCH:')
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
