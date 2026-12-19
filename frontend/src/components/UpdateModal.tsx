import { Download, ExternalLink, Sparkles, X } from 'lucide-react'
import { nativeOpenUrl } from '../lib/api'
import type { UpdateInfo } from '../lib/types'

interface UpdateModalProps {
  info: UpdateInfo
  downloading: boolean
  progress: number
  installerPath: string
  onDownload: () => void
  onLaunch: () => void
  onClose: () => void
}

export function UpdateModal({
  info,
  downloading,
  progress,
  installerPath,
  onDownload,
  onLaunch,
  onClose,
}: UpdateModalProps) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
      <div className="w-full max-w-lg rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-5 py-4 border-b border-[var(--border-subtle)]">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-xl bg-[var(--accent)]/15 text-[var(--accent)]">
              <Sparkles className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold">
                Update Available — v{info.latest_version}
              </h2>
              <p className="text-xs text-[var(--text-muted)]">
                Current: v{info.current_version}
                {info.release_date ? ` · Released ${info.release_date}` : ''}
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg hover:bg-[var(--bg-elevated)] text-[var(--text-muted)] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="px-5 py-4 max-h-72 overflow-y-auto space-y-3 text-xs text-[#d6d9e0] leading-relaxed">
          {info.notes && <p className="whitespace-pre-wrap">{info.notes}</p>}
          {info.improvements && info.improvements.length > 0 && (
            <div>
              <div className="font-semibold text-white mb-1">Improvements</div>
              <ul className="list-disc pl-4 space-y-1 text-[var(--text-muted)]">
                {info.improvements.map((x, i) => (
                  <li key={i}>{x}</li>
                ))}
              </ul>
            </div>
          )}
          {downloading && (
            <div className="pt-2 space-y-1.5">
              <div className="flex justify-between text-[11px] text-[var(--text-muted)]">
                <span>Downloading & verifying SHA-256...</span>
                <span className="tabular-nums">{progress >= 0 ? `${progress}%` : '...'}</span>
              </div>
              <div className="h-2 rounded-full bg-[var(--bg-elevated)] overflow-hidden">
                <div
                  className="h-full bg-[var(--accent)] transition-all duration-200"
                  style={{ width: `${Math.max(4, progress)}%` }}
                />
              </div>
            </div>
          )}
        </div>

        <div className="flex items-center justify-end gap-2 px-5 py-3.5 border-t border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40">
          <button
            onClick={onClose}
            className="px-3.5 py-2 rounded-lg text-xs font-medium bg-[var(--bg-elevated)] hover:bg-[#2a2e38] transition cursor-pointer"
          >
            Later
          </button>
          {info.release_url && (
            <button
              onClick={() => nativeOpenUrl(info.release_url!)}
              className="flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium bg-[var(--bg-elevated)] hover:bg-[#2a2e38] transition cursor-pointer"
            >
              <ExternalLink className="w-3.5 h-3.5" />
              Release Page
            </button>
          )}
          {installerPath ? (
            <button
              onClick={onLaunch}
              className="px-4 py-2 rounded-lg text-xs font-semibold bg-[var(--success)] text-black hover:brightness-110 transition cursor-pointer"
            >
              Install & Restart
            </button>
          ) : info.download_url ? (
            <button
              disabled={downloading}
              onClick={onDownload}
              className="flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] disabled:opacity-50 transition cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              {downloading ? 'Downloading...' : 'Download Update'}
            </button>
          ) : null}
        </div>
      </div>
    </div>
  )
}
