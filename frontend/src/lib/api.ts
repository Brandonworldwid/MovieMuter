let cachedToken: string | null = null

export function getAuthToken(): string {
  if (cachedToken !== null) return cachedToken
  const meta = document.querySelector('meta[name="mm-token"]')
  const val = meta?.getAttribute('content') || ''
  cachedToken = val
  return val
}

export async function ensureAuthToken(): Promise<string> {
  const existing = getAuthToken()
  if (existing) return existing
  if (window.pywebview?.api?.get_auth_token) {
    const t = await window.pywebview.api.get_auth_token()
    if (t) cachedToken = t
    return t || ''
  }
  return ''
}

async function request<T>(
  method: string,
  path: string,
  body?: unknown,
  timeoutMs = 60_000
): Promise<T> {
  const token = await ensureAuthToken()
  const headers: Record<string, string> = {}
  if (token) headers['X-MM-Token'] = token
  if (body !== undefined) headers['Content-Type'] = 'application/json'

  const resp = await fetch(path, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(timeoutMs),
  })
  if (!resp.ok) {
    let msg = `Request failed (${resp.status})`
    try {
      const err = await resp.json()
      if (err?.detail) msg = String(err.detail)
    } catch {
      // ignore non-json error body
    }
    throw new Error(msg)
  }
  return resp.json() as Promise<T>
}

export const api = {
  get: <T>(path: string) => request<T>('GET', path),
  post: <T>(path: string, body?: unknown) => request<T>('POST', path, body),
  put: <T>(path: string, body?: unknown) => request<T>('PUT', path, body),
  del: <T>(path: string) => request<T>('DELETE', path),
}

export function getClipUrl(params: {
  path: string
  start: number
  end: number
  audioIndex?: number
}): string {
  const qs = new URLSearchParams({
    path: params.path,
    start: String(Math.max(0, params.start)),
    end: String(Math.max(0.5, params.end)),
    audio_index: String(params.audioIndex ?? 0),
  })
  const token = getAuthToken()
  if (token) qs.set('token', token)
  return `/api/verify/clip?${qs.toString()}`
}

export function getCensorPreviewUrl(params: {
  effect: string
  bleepStyle?: string
  customWav?: string
}): string {
  const qs = new URLSearchParams({
    effect: params.effect,
    bleep_style: params.bleepStyle || '1000hz',
  })
  if (params.customWav) qs.set('custom_wav', params.customWav)
  const token = getAuthToken()
  if (token) qs.set('token', token)
  return `/api/audio/censor-preview?${qs.toString()}`
}

export function getDubbingPreviewUrl(previewPath: string): string {
  const qs = new URLSearchParams({ path: previewPath })
  const token = getAuthToken()
  if (token) qs.set('token', token)
  return `/api/dubbing/preview-audio?${qs.toString()}`
}

export function getSceneGuardThumbUrl(filename: string): string {
  const token = getAuthToken()
  const qs = token ? `?token=${encodeURIComponent(token)}` : ''
  return `/api/scene-guard/thumb/${encodeURIComponent(filename)}${qs}`
}

export function getTrailerThumbUrl(filename: string): string {
  const token = getAuthToken()
  const qs = token ? `?token=${encodeURIComponent(token)}` : ''
  return `/api/trailer/thumb/${encodeURIComponent(filename)}${qs}`
}

export const SEP_ENGINE_SHORT_LABELS: Record<string, string> = {
  bandit_dnr: 'Cinema DnR (Bandit-64)',
  dbs_tiger_dnr: 'Cinema DnR (DBS-TIGER)',
  bs_roformer: 'BS-RoFormer',
  mel_band_roformer: 'Mel-Band RoFormer',
  htdemucs: 'HTDemucs AI',
}

const SEP_FALLBACK_ORDER = ['bandit_dnr', 'dbs_tiger_dnr', 'bs_roformer', 'mel_band_roformer', 'htdemucs']

export function resolveSeparatorFallbackLabel(
  requestedId: string,
  activeId: string,
  enginesMap: Record<string, { available?: boolean } | undefined>,
): string {
  const req = (requestedId || '').toLowerCase()
  const act = (activeId || '').toLowerCase()
  const candidates = Array.from(new Set([act, ...SEP_FALLBACK_ORDER])).filter((id) => id && id !== req)
  for (const cid of candidates) {
    if (enginesMap[cid]?.available) return SEP_ENGINE_SHORT_LABELS[cid] || cid
  }
  return SEP_ENGINE_SHORT_LABELS.htdemucs
}

export function connectEvents(onEvent: (evt: any) => void, onStatus?: (connected: boolean) => void): () => void {
  let ws: WebSocket | null = null
  let closed = false
  let timer: number | null = null

  const open = async () => {
    if (closed) return
    const token = await ensureAuthToken()
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const url = `${proto}//${window.location.host}/ws/events${token ? `?token=${encodeURIComponent(token)}` : ''}`
    ws = new WebSocket(url)
    ws.onopen = () => onStatus?.(true)
    ws.onmessage = (e) => {
      try {
        onEvent(JSON.parse(e.data))
      } catch {
        // ignore malformed frames
      }
    }
    ws.onclose = () => {
      onStatus?.(false)
      if (!closed) {
        timer = window.setTimeout(open, 1500)
      }
    }
    ws.onerror = () => {
      ws?.close()
    }
  }

  open()
  return () => {
    closed = true
    if (timer !== null) window.clearTimeout(timer)
    ws?.close()
  }
}

export const isDesktopShell = () => Boolean(window.pywebview?.api)

export async function nativePickFiles(title?: string, fileTypes?: string[], allowMultiple = true): Promise<string[]> {
  if (window.pywebview?.api?.pick_files) {
    return window.pywebview.api.pick_files(title, fileTypes, allowMultiple)
  }
  const entered = window.prompt(title || 'Enter full file path(s), separated by |:')
  if (!entered) return []
  return entered.split('|').map((s) => s.trim()).filter(Boolean)
}

export async function nativePickFolder(title?: string): Promise<string> {
  if (window.pywebview?.api?.pick_folder) {
    return window.pywebview.api.pick_folder(title)
  }
  return (window.prompt(title || 'Enter full folder path:') || '').trim()
}

export async function nativePickSaveFile(defaultName: string, fileTypes?: string[]): Promise<string> {
  if (window.pywebview?.api?.pick_save_file) {
    return window.pywebview.api.pick_save_file(defaultName, fileTypes)
  }
  return (window.prompt('Enter full output file path:', defaultName) || '').trim()
}

export async function nativeReveal(path: string): Promise<void> {
  if (window.pywebview?.api?.reveal_in_explorer) {
    await window.pywebview.api.reveal_in_explorer(path)
  } else {
    await api.post('/api/shell/open', { path, reveal: true })
  }
}

export async function nativeOpenPath(path: string): Promise<void> {
  if (window.pywebview?.api?.open_path) {
    await window.pywebview.api.open_path(path)
  } else {
    await api.post('/api/shell/open', { path, reveal: false })
  }
}

export async function nativeOpenUrl(url: string): Promise<void> {
  if (window.pywebview?.api?.open_url) {
    await window.pywebview.api.open_url(url)
  } else {
    window.open(url, '_blank', 'noopener,noreferrer')
  }
}

export function basename(p: string): string {
  if (!p) return ''
  return p.replace(/\\/g, '/').split('/').pop() || p
}

export function formatTime(sec: number): string {
  const s = Math.max(0, sec || 0)
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  const rem = s % 60
  if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${rem.toFixed(2).padStart(5, '0')}`
  return `${String(m).padStart(2, '0')}:${rem.toFixed(2).padStart(5, '0')}`
}
