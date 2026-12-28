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
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-6">
      <div className="w-full max-w-xl rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-6 py-5 border-b border-[var(--border-subtle)]">
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-xl bg-[var(--accent)]/15 text-[var(--accent)]">
              <Sparkles className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-base font-semibold">
                Update Available — v{info.latest_version}
              </h2>
              <p className="text-xs text-[var(--text-muted)] mt-0.5">
                Current: v{info.current_version}
                {info.release_date ? ` · Released ${info.release_date}` : ''}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close update modal"
            className="p-2 rounded-xl hover:bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-white cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="px-6 py-5 max-h-80 overflow-y-auto space-y-4 text-sm text-[var(--text-secondary)] leading-relaxed">
          {info.notes && <p className="whitespace-pre-wrap">{info.notes}</p>}
          {info.improvements && info.improvements.length > 0 && (
            <div>
              <div className="font-semibold text-white mb-1.5">Improvements</div>
              <ul className="list-disc pl-5 space-y-1 text-[var(--text-muted)] text-[13px]">
                {info.improvements.map((x, i) => (
                  <li key={i}>{x}</li>
                ))}
              </ul>
            </div>
          )}
          {downloading && (
            <div className="pt-2 space-y-1.5">
              <div className="flex justify-between text-xs text-[var(--text-muted)]">
                <span>Downloading & verifying SHA-256...</span>
                <span className="tabular-nums font-medium">{progress >= 0 ? `${progress}%` : '...'}</span>
              </div>
              <div className="h-2.5 rounded-full bg-[var(--bg-elevated)] overflow-hidden">
                <div
                  className="h-full bg-[var(--accent)] transition-[width] duration-200"
                  style={{ width: `${Math.max(4, progress)}%` }}
                />
              </div>
            </div>
          )}
        </div>

        <div className="flex items-center justify-end gap-2.5 px-6 py-4 border-t border-[var(--border-subtle)] bg-[var(--bg-elevated)]/35">
          <button
            type="button"
            onClick={onClose}
            className="h-10 px-4 rounded-xl text-sm font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] transition cursor-pointer"
          >
            Later
          </button>
          {info.release_url && (
            <button
              type="button"
              onClick={() => nativeOpenUrl(info.release_url!)}
              className="h-10 flex items-center gap-2 px-4 rounded-xl text-sm font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] transition cursor-pointer"
            >
              <ExternalLink className="w-4 h-4" />
              Release Page
            </button>
          )}
          {installerPath ? (
            <button
              type="button"
              onClick={onLaunch}
              className="h-10 px-5 rounded-xl text-sm font-semibold bg-[var(--success)] text-black hover:brightness-110 transition cursor-pointer"
            >
              Install & Restart
            </button>
          ) : info.download_url ? (
            <button
              type="button"
              disabled={downloading}
              onClick={onDownload}
              className="h-10 flex items-center gap-2 px-5 rounded-xl text-sm font-semibold bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] disabled:opacity-50 transition cursor-pointer"
            >
              <Download className="w-4 h-4" />
              {downloading ? 'Downloading...' : 'Download Update'}
            </button>
          ) : null}
        </div>
      </div>
    </div>
  )
}
