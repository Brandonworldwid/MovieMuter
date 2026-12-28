import { Download, Sparkles } from 'lucide-react'
import { api, resolveSeparatorFallbackLabel } from '../lib/api'
import type { JobState, RuntimeStatus, SeparatorEngineInfo, SettingsMap } from '../lib/types'

const FALLBACK_ENGINES: SeparatorEngineInfo[] = [
  {
    id: 'bandit_dnr',
    name: 'Cinema DnR — Bandit-64',
    short_name: 'Cinema DnR (Bandit-64)',
    category: 'cinema_dnr',
    model_id: 'bandit_dnr',
    benchmark: '64-band DnR (Speech/FX/Music) · 142 MB',
    recommended_for: 'Best overall Movies & TV Shows',
    description: '3-stem film/TV separator splitting Dialogue, Music, and SFX.',
    pros: ['Protects explosions & gunfire; distinguishes sung lyrics from spoken swears'],
    cons: ['Heavier than HTDemucs on full-movie extraction'],
  },
  {
    id: 'dbs_tiger_dnr',
    name: 'Cinema DnR — DBS-TIGER',
    short_name: 'Cinema DnR (DBS-TIGER)',
    category: 'cinema_dnr',
    model_id: 'dbs_tiger_dnr',
    benchmark: '15.90 dB Speech SI-SDR · 3.9 MB',
    recommended_for: 'Fastest Cinema Filtering / Express Mode / CPU',
    description: 'Ultra-light 1.0M-param Dynamic Band Splitting 3-stem cinema model.',
    pros: ['Tiny 3.9 MB model with 15.90 dB dialogue isolation; fast on CPU/laptops'],
    cons: ['Slightly lower music/SFX fidelity than Bandit-64 on dense scores'],
  },
  {
    id: 'bs_roformer',
    name: 'BS-RoFormer Vocals (viperx)',
    short_name: 'BS-RoFormer',
    category: 'music_vocal',
    model_id: 'bs_roformer',
    benchmark: '12.97 dB Vocal SDR · 610 MB',
    recommended_for: 'Music/Song Muting, Musicals & Hardest Bleed',
    description: 'Top-tier band-split RoPE transformer for pure vocal isolation.',
    pros: ['Highest raw vocal isolation (+3.8 dB SDR over HTDemucs)'],
    cons: ['610 MB download; treats sung lyrics the same as spoken dialogue'],
  },
  {
    id: 'mel_band_roformer',
    name: 'Mel-Band RoFormer Vocals (viperx)',
    short_name: 'Mel-Band RoFormer',
    category: 'music_vocal',
    model_id: 'mel_band_roformer',
    benchmark: '11.43 dB Vocal SDR · 961 MB',
    recommended_for: 'Smooth Backing Music & Soundtrack Preservation',
    description: 'Perceptual mel-band transformer with smooth instrumental bed.',
    pros: ['Lowest-artifact music bed after removing vocals'],
    cons: ['Largest download (961 MB); treats sung lyrics as dialogue'],
  },
  {
    id: 'htdemucs',
    name: 'HTDemucs (4-Stem)',
    short_name: 'HTDemucs AI',
    category: 'htdemucs',
    model_id: 'htdemucs',
    benchmark: '~9.0 dB Vocal SDR · 84 MB',
    recommended_for: 'Fast All-Rounder & Default Built-In Engine',
    description: 'Fast 4-stem music separator (vocals/drums/bass/other).',
    pros: ['Small 84 MB model and ~73x real-time on RTX 3060'],
    cons: ['Trained on music rather than film SFX'],
  },
]

interface SeparatorEnginesCardProps {
  draft: SettingsMap
  setField: <K extends keyof SettingsMap>(key: K, val: SettingsMap[K]) => void
  runtime: RuntimeStatus | null
  job: JobState
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void
}

export function SeparatorEnginesCard({
  draft,
  setField,
  runtime,
  job,
  onToast,
}: SeparatorEnginesCardProps) {
  const sepEngines =
    runtime?.separator_engines && runtime.separator_engines.length > 0
      ? runtime.separator_engines
      : FALLBACK_ENGINES
  const activeSepId = (draft.vocal_separator_engine || 'htdemucs').toLowerCase()
  const selectedEng =
    sepEngines.find((e) => e.id === activeSepId) || sepEngines[sepEngines.length - 1]
  const engAvailMap = runtime?.htdemucs?.engines || {}
  const selectedEngCached = Boolean(engAvailMap[selectedEng.id]?.available)

  return (
    <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
      <div>
        <h2 className="text-sm font-semibold flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-[#c084fc]" />
          Vocal / Dialogue Separation Engine
        </h2>
        <p className="text-xs text-[var(--text-muted)] mt-0.5">
          Pick Cinema DnR for movies/TV or RoFormer for music &amp; hardest vocal bleed
        </p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
        {sepEngines.map((eng) => {
          const active = activeSepId === eng.id
          const cached = Boolean(engAvailMap[eng.id]?.available)
          return (
            <button
              key={eng.id}
              type="button"
              onClick={() => setField('vocal_separator_engine', eng.id)}
              className={`text-left rounded-xl border p-3 transition cursor-pointer ${
                active
                  ? 'border-[#a855f7] bg-[#a855f7]/12'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:bg-[var(--bg-hover)]'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold truncate">{eng.short_name}</span>
                <span
                  className={`px-1.5 py-0.5 rounded-full text-[9.5px] font-semibold shrink-0 ${
                    cached
                      ? 'bg-[var(--success)]/15 text-[var(--success)]'
                      : 'bg-white/10 text-[var(--text-muted)]'
                  }`}
                >
                  {cached ? 'Cached' : eng.id === 'htdemucs' ? 'Built-in' : 'Download'}
                </span>
              </div>
              <div className="text-[10.5px] text-[#d8b4fe] mt-1 truncate">
                {eng.recommended_for}
              </div>
            </button>
          )
        })}
      </div>

      <div className="rounded-xl bg-[var(--bg-elevated)]/65 border border-[var(--border-subtle)] p-3.5 space-y-2 text-xs">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <span className="font-semibold text-[var(--text-primary)]">{selectedEng.name}</span>
          <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-[var(--accent)]/15 text-[var(--accent)]">
            {selectedEng.benchmark}
          </span>
        </div>
        <p className="text-[11.5px] text-[var(--text-muted)]">{selectedEng.description}</p>
        <div className="space-y-1 pt-1">
          {selectedEng.pros.map((p) => (
            <div key={p} className="text-[11px] text-[var(--success)] leading-snug">
              + {p}
            </div>
          ))}
          {selectedEng.cons.map((c) => (
            <div key={c} className="text-[11px] text-[var(--warning)] leading-snug">
              - {c}
            </div>
          ))}
        </div>
        {!selectedEngCached && selectedEng.id !== 'htdemucs' && (
          <div className="pt-2 flex items-center justify-between gap-2 flex-wrap border-t border-[var(--border-subtle)]">
            <span className="text-[11px] text-[var(--text-muted)]">
              Not cached yet — falls back to{' '}
              {resolveSeparatorFallbackLabel(selectedEng.id, activeSepId, engAvailMap)} until
              downloaded.
            </span>
            <button
              type="button"
              disabled={job.busy}
              onClick={() =>
                api
                  .post('/api/models/download', { model_id: selectedEng.model_id })
                  .catch((e: unknown) =>
                    onToast(e instanceof Error ? e.message : 'Download failed', 'error')
                  )
              }
              className="h-7 px-3 inline-flex items-center gap-1 rounded-lg bg-[var(--accent)] text-white text-[11px] font-semibold disabled:opacity-40 cursor-pointer"
            >
              <Download className="w-3 h-3" /> Download
            </button>
          </div>
        )}
      </div>
    </div>
  )
}
