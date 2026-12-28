import { useCallback, useEffect, useRef, useState } from 'react'
import { ensureAuthToken, getCensorPreviewUrl } from './api'

export interface CensorPreviewParams {
  effect: string
  bleepStyle?: string
  customWav?: string
}

export function useCensorPreview(onError?: (msg: string) => void) {
  const [playingKey, setPlayingKey] = useState<string | null>(null)
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const blobUrlRef = useRef<string | null>(null)
  const activeKeyRef = useRef<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  const stop = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
    }
    if (audioRef.current) {
      try {
        audioRef.current.pause()
        audioRef.current.src = ''
      } catch {
        // ignore audio teardown errors
      }
      audioRef.current = null
    }
    if (blobUrlRef.current) {
      try {
        URL.revokeObjectURL(blobUrlRef.current)
      } catch {
        // ignore revoke errors
      }
      blobUrlRef.current = null
    }
    activeKeyRef.current = null
    setPlayingKey(null)
  }, [])

  useEffect(() => stop, [stop])

  const togglePlay = useCallback(
    async (key: string, params: CensorPreviewParams) => {
      if (activeKeyRef.current === key) {
        stop()
        return
      }
      stop()

      const controller = new AbortController()
      abortRef.current = controller
      activeKeyRef.current = key
      setPlayingKey(key)

      try {
        const token = await ensureAuthToken()
        const url = getCensorPreviewUrl(params)
        const resp = await fetch(url, {
          headers: token ? { 'X-MM-Token': token } : undefined,
          signal: controller.signal,
        })
        if (!resp.ok) {
          let msg = `Preview failed (${resp.status})`
          try {
            const err = await resp.json()
            if (err?.detail) msg = String(err.detail)
          } catch {
            // ignore non-json error body
          }
          if (activeKeyRef.current === key) {
            stop()
            onError?.(msg)
          }
          return
        }

        const blob = await resp.blob()
        if (controller.signal.aborted || activeKeyRef.current !== key) {
          return
        }
        const blobUrl = URL.createObjectURL(blob)
        blobUrlRef.current = blobUrl
        const audio = new Audio(blobUrl)
        audioRef.current = audio

        const cleanup = () => {
          if (audioRef.current === audio) {
            audioRef.current = null
          }
          if (blobUrlRef.current === blobUrl) {
            try {
              URL.revokeObjectURL(blobUrl)
            } catch {
              // ignore
            }
            blobUrlRef.current = null
          }
          if (activeKeyRef.current === key) {
            activeKeyRef.current = null
            setPlayingKey(null)
          }
        }

        audio.addEventListener('ended', cleanup)
        audio.addEventListener('pause', cleanup)
        audio.addEventListener('error', () => {
          cleanup()
          onError?.('Could not play audio preview.')
        })

        await audio.play()
      } catch (err: any) {
        if (err?.name === 'AbortError') return
        if (activeKeyRef.current === key) {
          stop()
          onError?.(err?.message || 'Could not play audio preview.')
        }
      }
    },
    [onError, stop]
  )

  return { playingKey, togglePlay, stop }
}
