import { useState } from 'react'
import { CheckCircle2, Cpu, Download, Sparkles, Volume2 } from 'lucide-react'
import type { HealthInfo } from '../lib/types'

interface FirstRunWizardProps {
  health: HealthInfo | null
  initialModel: string
  busy: boolean
  progress: number
  statusText: string
  onInstallCuda: () => void
  onInstallDemucs: () => void
  onFinish: (whisperModel: string) => void
}

const MODELS = [
  { id: 'large-v3', name: 'Whisper large-v3', desc: 'Best profanity accuracy (~4–5 min/movie on GPU).' },
  { id: 'large-v3-turbo', name: 'Whisper large-v3-turbo', desc: 'Fastest high accuracy (~90s/movie on GPU).' },
  { id: 'medium.en', name: 'Whisper medium.en', desc: 'Balanced speed & accuracy for English.' },
  { id: 'base.en', name: 'Whisper base.en', desc: 'Lightweight & fast (great for CPU-only PCs).' },
]

export function FirstRunWizard({
  health,
  initialModel,
  busy,
  progress,
  statusText,
  onInstallCuda,
  onInstallDemucs,
  onFinish,
}: FirstRunWizardProps) {
  const [step, setStep] = useState(0)
  const [model, setModel] = useState(initialModel || 'large-v3')

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-4">
      <div className="w-full max-w-xl rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-2xl overflow-hidden">
        <div className="px-6 pt-6 pb-4 flex items-center gap-3 border-b border-[var(--border-subtle)]">
          <img src="/logo.png" alt="MovieMuter Pro" className="w-10 h-10 rounded-xl" />
          <div>
            <h2 className="text-base font-semibold">Welcome to MovieMuter Pro</h2>
            <p className="text-xs text-[var(--text-muted)]">
              Quick setup — step {step + 1} of 3
            </p>
          </div>
        </div>

        <div className="p-6 min-h-[250px]">
          {step === 0 && (
            <div className="space-y-4">
              <div className="flex items-start gap-3">
                <Sparkles className="w-5 h-5 text-[var(--accent)] mt-0.5" />
                <div>
                  <h3 className="text-sm font-semibold">100% Local AI Profanity Filtering</h3>
                  <p className="text-xs text-[var(--text-muted)] mt-1 leading-relaxed">
                    Every movie stays strictly on your PC. MovieMuter transcribes dialogue with Whisper AI,
                    optionally isolates vocals with HTDemucs so music & surround sound stay untouched,
                    and censors both audio and subtitles in minutes.
                  </p>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-3 pt-2">
                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 p-3">
                  <div className="text-[11px] text-[var(--text-muted)]">FFmpeg</div>
                  <div className="text-xs font-semibold mt-0.5 text-[var(--success)]">
                    {health?.ffmpeg ? 'Ready' : 'Not detected — install via winget'}
                  </div>
                </div>
                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 p-3">
                  <div className="text-[11px] text-[var(--text-muted)]">GPU / CUDA</div>
                  <div className="text-xs font-semibold mt-0.5">
                    {health?.cuda_installed ? (
                      <span className="text-[var(--success)]">Installed</span>
                    ) : (
                      <span className="text-[var(--warning)]">Optional (recommended)</span>
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}

          {step === 1 && (
            <div className="space-y-3">
              <h3 className="text-sm font-semibold">Choose your default Whisper model</h3>
              <div className="space-y-2">
                {MODELS.map((m) => (
                  <button
                    key={m.id}
                    onClick={() => setModel(m.id)}
                    className={`w-full text-left rounded-xl border p-3 transition cursor-pointer ${
                      model === m.id
                        ? 'border-[var(--accent)] bg-[var(--accent)]/10'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:border-[#3b4150]'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold">{m.name}</span>
                      {model === m.id && <CheckCircle2 className="w-4 h-4 text-[var(--accent)]" />}
                    </div>
                    <p className="text-[11px] text-[var(--text-muted)] mt-0.5">{m.desc}</p>
                  </button>
                ))}
              </div>
            </div>
          )}

          {step === 2 && (
            <div className="space-y-3">
              <h3 className="text-sm font-semibold">Optional AI Accelerators</h3>
              <p className="text-xs text-[var(--text-muted)]">
                You can install these now or anytime from Settings → AI & Runtimes.
              </p>

              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 p-3.5 flex items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <Cpu className="w-5 h-5 text-[var(--accent)]" />
                  <div>
                    <div className="text-xs font-semibold">NVIDIA CUDA 12 / cuDNN 9</div>
                    <div className="text-[11px] text-[var(--text-muted)]">
                      Official PyPI wheels (~1.2 GB) for fast GPU Whisper.
                    </div>
                  </div>
                </div>
                {health?.cuda_installed ? (
                  <span className="text-xs font-semibold text-[var(--success)]">Installed</span>
                ) : (
                  <button
                    disabled={busy}
                    onClick={onInstallCuda}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-[var(--accent)] text-white disabled:opacity-50 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Install
                  </button>
                )}
              </div>

              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 p-3.5 flex items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <Volume2 className="w-5 h-5 text-[#a855f7]" />
                  <div>
                    <div className="text-xs font-semibold">HTDemucs Vocal-Only Engine</div>
                    <div className="text-[11px] text-[var(--text-muted)]">
                      Mutes only profanity vocals; keeps music & SFX intact.
                    </div>
                  </div>
                </div>
                {health?.htdemucs?.available ? (
                  <span className="text-xs font-semibold text-[var(--success)]">Installed</span>
                ) : (
                  <button
                    disabled={busy}
                    onClick={onInstallDemucs}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-[#7e22ce] text-white disabled:opacity-50 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Install
                  </button>
                )}
              </div>

              {busy && (
                <div className="pt-2 space-y-1">
                  <div className="flex justify-between text-[11px] text-[var(--text-muted)]">
                    <span className="truncate">{statusText}</span>
                    <span className="tabular-nums">{progress}%</span>
                  </div>
                  <div className="h-2 rounded-full bg-[var(--bg-elevated)] overflow-hidden">
                    <div
                      className="h-full bg-[var(--accent)] transition-all"
                      style={{ width: `${progress}%` }}
                    />
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        <div className="px-6 py-4 border-t border-[var(--border-subtle)] bg-[var(--bg-elevated)]/30 flex items-center justify-between">
          <button
            onClick={() => onFinish(model)}
            className="text-xs text-[var(--text-muted)] hover:text-white cursor-pointer"
          >
            Skip Setup
          </button>
          <div className="flex items-center gap-2">
            {step > 0 && (
              <button
                onClick={() => setStep((s) => s - 1)}
                className="px-3.5 py-2 rounded-lg text-xs font-medium bg-[var(--bg-elevated)] hover:bg-[#2a2e38] cursor-pointer"
              >
                Back
              </button>
            )}
            {step < 2 ? (
              <button
                onClick={() => setStep((s) => s + 1)}
                className="px-4 py-2 rounded-lg text-xs font-semibold bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] cursor-pointer"
              >
                Next
              </button>
            ) : (
              <button
                onClick={() => onFinish(model)}
                className="px-4 py-2 rounded-lg text-xs font-semibold bg-[var(--success)] text-black hover:brightness-110 cursor-pointer"
              >
                Start Using MovieMuter
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
