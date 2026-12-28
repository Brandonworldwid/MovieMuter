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
  { id: 'distil-large-v3', name: 'Distil-Whisper large-v3', desc: 'Fast English-tuned distilled large-v3 model.' },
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
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-6">
      <div className="w-full max-w-2xl rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-2xl overflow-hidden">
        <div className="px-7 pt-6 pb-5 border-b border-[var(--border-subtle)] space-y-4">
          <div className="flex items-center gap-3.5">
            <img src="/logo.png" alt="MovieMuter Pro" className="w-11 h-11 rounded-xl" />
            <div>
              <h2 className="text-lg font-semibold tracking-tight">Welcome to MovieMuter Pro</h2>
              <p className="text-[13px] text-[var(--text-muted)]">
                Quick setup — step {step + 1} of 3
              </p>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2">
            {['Overview', 'Whisper Model', 'Accelerators'].map((lbl, idx) => (
              <div key={lbl} className="space-y-1.5">
                <div
                  className={`h-1.5 rounded-full transition-colors ${
                    idx <= step ? 'bg-[var(--accent)]' : 'bg-[var(--bg-elevated)]'
                  }`}
                />
                <div
                  className={`text-[11px] font-medium ${
                    idx === step ? 'text-white' : 'text-[var(--text-muted)]'
                  }`}
                >
                  {lbl}
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="p-7 min-h-[290px]">
          {step === 0 && (
            <div className="space-y-5">
              <div className="flex items-start gap-3.5">
                <div className="p-2.5 rounded-xl bg-[var(--accent)]/15 text-[var(--accent)] shrink-0">
                  <Sparkles className="w-5 h-5" />
                </div>
                <div>
                  <h3 className="text-base font-semibold">100% Local AI Profanity Filtering</h3>
                  <p className="text-sm text-[var(--text-muted)] mt-1.5 leading-relaxed">
                    Every movie stays strictly on your PC. MovieMuter transcribes dialogue with
                    Whisper AI, optionally isolates vocals with HTDemucs so music & surround sound
                    stay untouched, and censors both audio and subtitles in minutes.
                  </p>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-3.5 pt-2">
                <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/65 p-4">
                  <div className="text-xs text-[var(--text-muted)]">FFmpeg</div>
                  <div
                    className={`text-sm font-semibold mt-1 ${
                      health?.ffmpeg ? 'text-[var(--success)]' : 'text-[var(--warning)]'
                    }`}
                  >
                    {health?.ffmpeg ? 'Ready' : 'Not detected — install via winget'}
                  </div>
                </div>
                <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/65 p-4">
                  <div className="text-xs text-[var(--text-muted)]">GPU / CUDA</div>
                  <div className="text-sm font-semibold mt-1">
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
            <div className="space-y-3.5">
              <h3 className="text-base font-semibold">Choose your default Whisper model</h3>
              <div className="space-y-2.5">
                {MODELS.map((m) => (
                  <button
                    type="button"
                    key={m.id}
                    onClick={() => setModel(m.id)}
                    className={`w-full text-left rounded-2xl border p-4 transition cursor-pointer ${
                      model === m.id
                        ? 'border-[var(--accent)] bg-[var(--accent)]/12'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/55 hover:bg-[var(--bg-hover)]'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-semibold">{m.name}</span>
                      {model === m.id && <CheckCircle2 className="w-5 h-5 text-[var(--accent)]" />}
                    </div>
                    <p className="text-xs text-[var(--text-muted)] mt-1">{m.desc}</p>
                  </button>
                ))}
              </div>
            </div>
          )}

          {step === 2 && (
            <div className="space-y-4">
              <div>
                <h3 className="text-base font-semibold">Optional AI Accelerators</h3>
                <p className="text-sm text-[var(--text-muted)] mt-1">
                  You can install these now or anytime from Settings → AI & Runtimes.
                </p>
              </div>

              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/65 p-4 flex items-center justify-between gap-4">
                <div className="flex items-center gap-3.5">
                  <Cpu className="w-5 h-5 text-[var(--accent)] shrink-0" />
                  <div>
                    <div className="text-sm font-semibold">NVIDIA CUDA 12 / cuDNN 9</div>
                    <div className="text-xs text-[var(--text-muted)] mt-0.5">
                      Official PyPI wheels (~1.2 GB) for fast GPU Whisper.
                    </div>
                  </div>
                </div>
                {health?.cuda_installed ? (
                  <span className="text-xs font-semibold text-[var(--success)] shrink-0">Installed</span>
                ) : (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={onInstallCuda}
                    className="h-9 px-4 flex items-center gap-1.5 rounded-xl text-xs font-semibold bg-[var(--accent)] text-white disabled:opacity-50 cursor-pointer shrink-0"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Install
                  </button>
                )}
              </div>

              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/65 p-4 flex items-center justify-between gap-4">
                <div className="flex items-center gap-3.5">
                  <Volume2 className="w-5 h-5 text-[#a855f7] shrink-0" />
                  <div>
                    <div className="text-sm font-semibold">HTDemucs Vocal-Only Engine</div>
                    <div className="text-xs text-[var(--text-muted)] mt-0.5">
                      Mutes only profanity vocals; keeps music & SFX intact.
                    </div>
                  </div>
                </div>
                {health?.htdemucs?.available ? (
                  <span className="text-xs font-semibold text-[var(--success)] shrink-0">Installed</span>
                ) : (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={onInstallDemucs}
                    className="h-9 px-4 flex items-center gap-1.5 rounded-xl text-xs font-semibold bg-[#7e22ce] text-white disabled:opacity-50 cursor-pointer shrink-0"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Install
                  </button>
                )}
              </div>

              {busy && (
                <div className="pt-2 space-y-1.5">
                  <div className="flex justify-between text-xs text-[var(--text-muted)]">
                    <span className="truncate">{statusText}</span>
                    <span className="tabular-nums font-medium">{progress}%</span>
                  </div>
                  <div className="h-2.5 rounded-full bg-[var(--bg-elevated)] overflow-hidden">
                    <div
                      className="h-full bg-[var(--accent)] transition-[width]"
                      style={{ width: `${progress}%` }}
                    />
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        <div className="px-7 py-4 border-t border-[var(--border-subtle)] bg-[var(--bg-elevated)]/35 flex items-center justify-between">
          <button
            type="button"
            onClick={() => onFinish(model)}
            className="text-sm text-[var(--text-muted)] hover:text-white cursor-pointer"
          >
            Skip Setup
          </button>
          <div className="flex items-center gap-2.5">
            {step > 0 && (
              <button
                type="button"
                onClick={() => setStep((s) => s - 1)}
                className="h-10 px-4 rounded-xl text-sm font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] cursor-pointer"
              >
                Back
              </button>
            )}
            {step < 2 ? (
              <button
                type="button"
                onClick={() => setStep((s) => s + 1)}
                className="h-10 px-5 rounded-xl text-sm font-semibold bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] cursor-pointer"
              >
                Next
              </button>
            ) : (
              <button
                type="button"
                onClick={() => onFinish(model)}
                className="h-10 px-5 rounded-xl text-sm font-semibold bg-[var(--success)] text-black hover:brightness-110 cursor-pointer"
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
