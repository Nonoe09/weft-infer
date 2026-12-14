// Renders images that belong to a message: uploads in the user's bubble and artefacts the
// agent generated. Thumbnails are native <img> elements over a data URL from Rust; the
// lightbox opens on click. No dependency, no object URL leak, no blob lifecycle to manage.

import { Copy, ExternalLink } from 'lucide-react'
import { useState } from 'react'

import type { Attachment, MediaArtifact } from '../../api/desktop'
import { useI18n } from '../../i18n'
import { MediaLightbox, type LightboxImage } from '../../components/MediaLightbox'
import { useStore } from '../../stores/createStore'
import { desktopStore } from '../../stores/desktop'
import { DocChip } from './DocArtifacts'
import { dimensions, fileName, isVideo, shortBytes, useMediaUrl, useStreamUrl } from './mediaCache'

/** The bound folder lets a generated `weft_media/x.png` resolve; '' for uploads. */
export function useMediaRoot(): string {
  const { session } = useStore(desktopStore)
  return session?.workspace_root ?? ''
}

function captionFor(item: { width?: number; height?: number; bytes?: number }): string {
  return [dimensions(item.width, item.height), item.bytes ? shortBytes(item.bytes) : '']
    .filter(Boolean)
    .join(' · ')
}

function Thumb({
  path,
  mime,
  label,
  caption,
  onOpen,
}: {
  path: string
  mime: string
  label: string
  caption: string
  onOpen: (image: LightboxImage) => void
}) {
  const root = useMediaRoot()
  const { t } = useI18n()
  const video = isVideo(mime, path)
  const src = useMediaUrl(video ? '' : path, root)
  const videoSrc = useStreamUrl(video ? path : '', root)
  return (
    <button
      type="button"
      onClick={() => src && !video && onOpen({ src, caption, name: label, bytes: 0 })}
      title={video ? `${label} · ${caption}` : `${label} · ${caption} · ${t('Click to enlarge')}`}
      className="block overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] transition-colors hover:border-[var(--border-strong)]"
    >
      {video ? (
        videoSrc ? (
          <video
            src={videoSrc}
            controls
            playsInline
            preload="metadata"
            className="max-h-[260px] w-full max-w-[380px] bg-black"
          />
        ) : (
          <span className="flex h-14 w-20 items-center justify-center text-[10px] text-[var(--text-tertiary)]">
            {t('Loading…')}
          </span>
        )
      ) : src ? (
        <img src={src} alt={label} className="max-h-[160px] max-w-[220px] object-cover" />
      ) : (
        <span className="flex h-14 w-20 items-center justify-center text-[10px] text-[var(--text-tertiary)]">
          loading…
        </span>
      )}
    </button>
  )
}

/** Attachments stored on one message (user uploads or an assistant artefact). */
export function MessageAttachments({ items }: { items: Attachment[] }) {
  const [open, setOpen] = useState<LightboxImage | null>(null)
  if (items.length === 0) return null
  return (
    <>
      <div className="flex flex-wrap gap-1.5">
        {items.map((item) =>
          item.kind === 'document' ? (
            <DocChip key={item.id} item={item} />
          ) : (
            <Thumb
              key={item.id}
              path={item.rel_path}
              mime={item.mime}
              label={item.name}
              caption={captionFor(item)}
              onOpen={setOpen}
            />
          ),
        )}
      </div>
      <MediaLightbox image={open} onClose={() => setOpen(null)} />
    </>
  )
}

function copy(text: string): void {
  if (navigator.clipboard) void navigator.clipboard.writeText(text)
}

/** One generated artefact: preview, size, path and a copy button. */
export function MediaArtifactCard({ artifact }: { artifact: MediaArtifact }) {
  const { t } = useI18n()
  const [open, setOpen] = useState<LightboxImage | null>(null)
  const [copied, setCopied] = useState(false)
  const root = useMediaRoot()
  const video = artifact.kind === 'video'
  const src = useMediaUrl(video ? '' : artifact.rel_path, root)
  const videoSrc = useStreamUrl(video ? artifact.rel_path : '', root)
  const caption = `${dimensions(artifact.width, artifact.height)} · ${Math.round(artifact.duration_ms / 1000)}s`
  return (
    <div className="mt-1.5 min-w-0 rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-canvas)] p-2">
      <div className="flex items-start gap-2">
        {video ? (
          videoSrc ? (
            <video
              src={videoSrc}
              controls
              playsInline
              preload="metadata"
              className="max-h-[280px] w-full max-w-[420px] rounded-[var(--radius-sm)] bg-black"
            />
          ) : (
            <span className="text-[11px] text-[var(--text-tertiary)]">{t('Loading…')}</span>
          )
        ) : (
          <button
            type="button"
            onClick={() => src && setOpen({ src, caption, name: fileName(artifact.rel_path), bytes: 0 })}
            title={t('Click to enlarge')}
            className="block overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border-subtle)]"
          >
            {src ? (
              <img
                src={src}
                alt={fileName(artifact.rel_path)}
                className="max-h-[240px] max-w-[320px] object-contain"
              />
            ) : (
              <span className="flex h-16 w-24 items-center justify-center text-[10px] text-[var(--text-tertiary)]">
                {t('Loading…')}
              </span>
            )}
          </button>
        )}
        <div className="min-w-0 flex-1 text-[10px] text-[var(--text-tertiary)]">
          <p className="truncate font-mono text-[10px] text-[var(--text-secondary)]" title={artifact.rel_path}>
            {artifact.rel_path}
          </p>
          <p className="tnum mt-0.5">{caption}</p>
          <div className="mt-1 flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                copy(artifact.rel_path)
                setCopied(true)
                window.setTimeout(() => setCopied(false), 1200)
              }}
              className="inline-flex items-center gap-1 hover:text-[var(--text-primary)]"
            >
              <Copy size={10} strokeWidth={1.5} /> {copied ? t('Copied') : t('Copy path')}
            </button>
            {artifact.kind === 'image' && src ? (
              <button
                type="button"
                onClick={() => setOpen({ src, caption, name: fileName(artifact.rel_path), bytes: 0 })}
                className="inline-flex items-center gap-1 hover:text-[var(--text-primary)]"
              >
                <ExternalLink size={10} strokeWidth={1.5} /> {t('Enlarge')}
              </button>
            ) : null}
          </div>
        </div>
      </div>
      <MediaLightbox image={open} onClose={() => setOpen(null)} />
    </div>
  )
}
