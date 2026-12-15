// Download job synchronisation: local desktop downloads arrive over Tauri events, remote
// engine downloads are polled from GET /v1/models/downloads, and cancel routes to the
// matching control domain (desktop downloader vs authenticated HTTP DELETE).

import { useCallback, useEffect, useRef, useState } from 'react'

import { api } from '../../api/client'
import type { CatalogView } from '../../api/desktop'
import { desktop, type DownloadProgress } from '../../api/desktop'
import { listenHost } from '../../api/hostBridge'
import type { RemoteDownloadTask } from '../../api/types'
import { refreshAll } from '../../stores/catalog'
import { caps } from '../../stores/desktop'
import type { MessageKey } from '../../i18n'

export interface CatalogJob {
  status: string
  error: string
  errorCode?: string
  mirror?: string
  filename?: string
  taskId?: string
  remote?: boolean
  done_bytes: number
  total_bytes: number
  speed_bps: number
}

export type Translate = (key: MessageKey, vars?: Record<string, string | number>) => string

export function mirrorDisplayName(mirror: string | undefined, t: Translate): string {
  if (mirror === 'hf') return t('Official HF')
  if (mirror === 'modelscope') return 'ModelScope'
  return 'HF-Mirror'
}

export function savedSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(1)} KB`
  return `${Math.round(bytes)} B`
}

export function isActiveDownload(job: CatalogJob | undefined): boolean {
  return Boolean(
    job && !['done', 'canceled', 'cancelled', 'error', 'failed', 'partial'].includes(job.status),
  )
}

export function hasSavedProgress(job: CatalogJob | undefined): boolean {
  return Boolean(
    job && job.done_bytes > 0 && ['error', 'failed', 'partial', 'paused'].includes(job.status),
  )
}

function localStatus(status: string): string {
  if (status === 'done') return 'done'
  if (status === 'canceled') return 'canceled'
  if (status === 'error') return 'error'
  if (status === 'paused') return 'paused'
  return 'downloading'
}

function remoteStatus(status: string): string {
  if (status === 'completed') return 'done'
  if (status === 'failed') return 'error'
  if (status === 'cancelled') return 'canceled'
  return status
}

export function toRemoteJob(task: RemoteDownloadTask): CatalogJob {
  return {
    status: remoteStatus(task.status),
    done_bytes: task.downloaded_bytes ?? task.done_bytes ?? 0,
    total_bytes: task.total_bytes,
    speed_bps: task.speed_bps,
    error: task.error ?? '',
    errorCode: task.error_code ?? '',
    mirror: task.mirror ?? '',
    filename: task.filename,
    taskId: task.id,
    remote: true,
  }
}

/// Maps stable backend error codes and legacy error text to one translatable key.
export function downloadErrorKey(job: CatalogJob | undefined): MessageKey | null {
  if (!job?.error) return null
  const code = job.errorCode ?? ''
  const low = job.error.toLowerCase()
  if (code === 'insufficient_disk' || low.includes('insufficient disk') || low.includes('no space'))
    return 'Insufficient disk space'
  if (code === 'mirror_not_found' || low.includes('not found') || low.includes('404'))
    return 'Mirror does not host this file'
  if (code === 'mirror_forbidden' || low.includes('forbidden') || low.includes('403') || low.includes('access denied'))
    return 'Mirror denied access to this file'
  if (code === 'mirror_auth' || low.includes('unauthorized') || low.includes('401'))
    return 'Mirror authentication failed'
  if (code === 'mirror_unreachable' || low.includes('network unavailable') || low.includes('could not resolve') || low.includes('failed to connect'))
    return 'Cannot reach mirror'
  if (code === 'range_not_supported' || low.includes('range not supported'))
    return 'Mirror does not support resume'
  if (code === 'redirect_error' || low.includes('too many redirects'))
    return 'Too many mirror redirects'
  if (
    code === 'mirror_unavailable' ||
    low.includes('temporarily unavailable') ||
    low.includes('502') ||
    low.includes('503') ||
    low.includes('504') ||
    low.includes('429')
  )
    return 'Mirror is temporarily unavailable'
  if (code === 'mirror_timeout' || low.includes('timed out') || low.includes('timeout'))
    return 'Mirror connection timed out'
  if (
    code === 'transfer_interrupted' ||
    low.includes('interrupted') ||
    low.includes('transfer closed') ||
    low.includes('recv failure')
  )
    return 'Transfer interrupted'
  return 'Download failed'
}

export function downloadErrorText(job: CatalogJob | undefined, t: Translate): string {
  if (!job?.error) return ''
  const code = job.errorCode ?? ''
  const low = job.error.toLowerCase()
  const mirror = job.remote && job.mirror ? mirrorDisplayName(job.mirror, t) : ''
  const sourceSuffix = mirror ? ` · ${t('Source: {mirror}', { mirror })}` : ''
  if (
    code === 'transfer_timeout' ||
    code === 'transfer_interrupted' ||
    low.includes('transfer interrupted')
  ) {
    return (
      t('Transfer interrupted (saved {size}; click to resume)', {
        size: savedSize(job.done_bytes),
      }) + sourceSuffix
    )
  }
  if (
    code === 'mirror_connect_timeout' ||
    code === 'mirror_timeout' ||
    low.includes('connection timed out') ||
    low.includes('timed out') ||
    low.includes('timeout')
  ) {
    return mirror
      ? t('Mirror connection timed out (source: {mirror})', { mirror })
      : t('Mirror connection timed out')
  }
  const key = downloadErrorKey(job)
  return key ? t(key) + sourceSuffix : ''
}

export function useCatalogDownloads(
  scope: 'active_profile' | 'local_machine',
  view: CatalogView | null,
  onRefresh: () => void,
) {
  const [jobs, setJobs] = useState<Record<string, CatalogJob>>({})
  const viewRef = useRef(view)
  viewRef.current = view
  const refreshRef = useRef(onRefresh)
  refreshRef.current = onRefresh
  const previous = useRef<Record<string, string>>({})

  useEffect(() => {
    if (!caps.isDesktop) return
    let off = (): void => undefined
    void listenHost<DownloadProgress>('download:progress', (progress) => {
      const job: CatalogJob = {
        status: localStatus(progress.status),
        done_bytes: progress.done_bytes,
        total_bytes: progress.total_bytes,
        speed_bps: progress.speed_bps,
        error: progress.error,
        filename: progress.filename,
        remote: false,
      }
      setJobs((prev) => ({ ...prev, [progress.id]: job }))
      if (progress.status === 'done') void refreshAll()
    }).then((fn) => {
      off = fn
    })
    return () => off()
  }, [])

  useEffect(() => {
    if (scope !== 'active_profile') return
    let stopped = false
    let timer = 0
    const tick = async (): Promise<void> => {
      try {
        const response = await api.remoteDownloads()
        if (stopped) return
        const models = viewRef.current?.models ?? []
        const updates: Record<string, CatalogJob> = {}
        let completed = false
        for (const task of response.data) {
          const matched = models.find((model) => model.filename === task.filename)
          const key =
            task.model_id && models.some((model) => model.id === task.model_id)
              ? task.model_id
              : matched?.id ?? task.model_id ?? task.id
          updates[key] = toRemoteJob(task)
          const before = previous.current[task.id]
          if (task.status === 'completed' && before && before !== 'completed') completed = true
          previous.current[task.id] = task.status
        }
        setJobs((prev) => {
          const next: Record<string, CatalogJob> = {}
          for (const [key, job] of Object.entries(prev)) {
            if (!job.remote || updates[key]) next[key] = job
          }
          return { ...next, ...updates }
        })
        if (completed) refreshRef.current()
      } catch {
        // A transient engine restart must not blank the downloads panel.
      }
      if (!stopped) timer = window.setTimeout(() => void tick(), 500)
    }
    void tick()
    return () => {
      stopped = true
      window.clearTimeout(timer)
    }
  }, [scope])

  const trackRemoteTask = useCallback((task: RemoteDownloadTask) => {
    const models = viewRef.current?.models ?? []
    const matched = models.find((model) => model.filename === task.filename)
    const key =
      task.model_id && models.some((model) => model.id === task.model_id)
        ? task.model_id
        : matched?.id ?? task.model_id ?? task.id
    setJobs((prev) => ({ ...prev, [key]: toRemoteJob(task) }))
  }, [])

  const cancelJob = useCallback(
    async (id: string): Promise<void> => {
      const job = jobs[id]
      if (!job) return
      if (job.remote && job.taskId) {
        try {
          const task = await api.cancelRemoteDownload(job.taskId)
          setJobs((prev) => ({ ...prev, [id]: toRemoteJob(task) }))
        } catch {
          // The poll loop will reconcile the terminal state on the next tick.
        }
        return
      }
      if (caps.isDesktop) desktop.models.cancelDownload(id)
    },
    [jobs],
  )

  return { jobs, cancelJob, trackRemoteTask }
}
