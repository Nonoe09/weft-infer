// Pending attachments: image thumbnails (click to enlarge) and document chips.
import { ImagePlus, X } from 'lucide-react'
import { useState } from 'react'

import type { Attachment } from '../../api/desktop'
import { MediaLightbox, type LightboxImage } from '../../components/MediaLightbox'
import { useI18n } from '../../i18n'
import { DocChip } from './DocArtifacts'
import { dimensions, shortBytes, useMediaUrl } from './mediaCache'

function Thumb({ item, onRemove, onOpen }: { item: Attachment; onRemove: () => void; onOpen: (image: LightboxImage) => void }) {
  const { t } = useI18n()
  const src = useMediaUrl(item.rel_path, '')
  const meta = [dimensions(item.width, item.height), shortBytes(item.bytes)].filter(Boolean).join(' · ')
  return (
    <div className="relative flex-none">
      <button
        type="button"
        onClick={() => src && onOpen({ src, caption: meta, name: item.name, bytes: item.bytes })}
        className="block h-12 w-12 overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)]"
      >
        {src ? (
          <img src={src} alt={item.name} title={`${item.name}${meta ? ` · ${meta}` : ''}`} className="h-full w-full object-cover" />
        ) : (
          <span className="flex h-full w-full items-center justify-center text-[var(--text-tertiary)]">
            <ImagePlus size={14} strokeWidth={1.5} />
          </span>
        )}
      </button>
      <button
        type="button"
        onClick={onRemove}
        aria-label={`Remove ${item.name}`}
        title={t('Remove image')}
        className="absolute -top-1 -right-1 flex h-4 w-4 items-center justify-center rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--error-text)]"
      >
        <X size={9} strokeWidth={2} />
      </button>
    </div>
  )
}

export function AttachmentStrip({ items, onRemove }: { items: Attachment[]; onRemove: (id: string) => void }) {
  const { t } = useI18n()
  const [open, setOpen] = useState<LightboxImage | null>(null)
  if (items.length === 0) return null
  return (
    <>
      <div className="flex flex-wrap items-center gap-1.5" aria-label={t('Attach files')}>
        {items.map((item) =>
          item.kind === 'document' ? (
            <DocChip key={item.id} item={item} onRemove={onRemove} />
          ) : (
            <Thumb key={item.id} item={item} onRemove={() => onRemove(item.id)} onOpen={setOpen} />
          ),
        )}
        {items.length >= 6 ? <span className="text-[10px] text-[var(--text-tertiary)]">{t('{n} image limit', { n: 6 })}</span> : null}
      </div>
      <MediaLightbox image={open} onClose={() => setOpen(null)} />
    </>
  )
}
