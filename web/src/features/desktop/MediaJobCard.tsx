// A generation in flight or just finished, rendered from the job row.
//
// Progress arrives as a throttled `media:job_update`; the bar is a plain div width, and
// Cancel calls the engine, which flips the flag the adapter polls (ComfyUI `/interrupt`,
// a killed `sd` process tree).

import { X } from 'lucide-react'

import type { MediaJob } from '../../api/desktop'
import { useI18n } from '../../i18n'
import { Badge, Button } from '../../components/controls'
import { cancelJob } from '../../stores/media'
import { useMediaRoot } from './MediaArtifacts'
import { fileName, isVideo, useMediaUrl, useStreamUrl } from './mediaCache'

const TONE: Record<MediaJob['status'], 'neutral' | 'accent' | 'exact' | 'error' | 'approx'> = {
  queued: 'neutral',
  running: 'accent',
  done: 'exact',
  failed: 'error',
  canceled: 'approx',
}

function Result({ job }: { job: MediaJob }) {
  const root = useMediaRoot()
  const video = isVideo(job.output_mime, job.output_rel_path)
  const src = useMediaUrl(video ? '' : job.output_rel_path, root)
  const videoSrc = useStreamUrl(video ? job.output_rel_path : '', root)
  if (video ? !videoSrc : !src) return null
  return video ? (
    <video
      src={videoSrc}
      controls
      playsInline
      preload="metadata"
      className="mt-1 max-h-[280px] w-full max-w-[420px] rounded-[var(--radius-sm)] bg-black"
    />
  ) : (
    <img
      src={src}
      alt={fileName(job.output_rel_path)}
      className="mt-1 max-h-[240px] max-w-[320px] rounded-[var(--radius-sm)] object-contain"
    />
  )
}

const STATUS: Record<MediaJob['status'], 'queued' | 'running' | 'done' | 'failed' | 'canceled'> = {
  queued: 'queued', running: 'running', done: 'done', failed: 'failed', canceled: 'canceled',
}

export function MediaJobCard({ job }: { job: MediaJob }) {
  const { t } = useI18n()
  const live = job.status === 'queued' || job.status === 'running'
  const label = t(STATUS[job.status])
  return (
    <div className="mb-1.5 min-w-0 rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2 py-1.5">
      <div className="flex items-center gap-2">
        <span className="flex-none text-[var(--chart-2)]">{job.kind === 'video' ? '▶' : '▣'}</span>
        <span className="flex-none font-mono text-[11px] text-[var(--text-primary)]">
          {job.kind === 'video' ? t('Generate video') : t('Generate image')}
        </span>
        <span className="min-w-0 flex-1 truncate text-[10px] text-[var(--text-tertiary)]" title={job.prompt}>
          {job.note && live ? job.note : job.prompt}
        </span>
        <Badge tone={TONE[job.status]}>{label}</Badge>
        {live ? (
          <Button variant="ghost" onClick={() => void cancelJob(job.id)} title={t('Cancel this generation')}>
            <X size={10} strokeWidth={2} /> {t('Cancel')}
          </Button>
        ) : null}
      </div>
      {live ? (
        <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-[var(--bg-hover)]">
          <div
            className="h-full rounded-full bg-[var(--chart-1)] transition-[width] duration-300"
            style={{ width: `${Math.max(3, Math.min(100, job.progress))}%` }}
          />
        </div>
      ) : null}
      {job.error && job.status !== 'done' && job.status !== 'canceled' ? (
        <p className="mt-1 text-[10px] break-words text-[var(--error-text)]">{job.error}</p>
      ) : null}
      {job.status === 'done' ? <Result job={job} /> : null}
    </div>
  )
}
