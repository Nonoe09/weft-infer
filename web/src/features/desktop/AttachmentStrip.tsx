// Compact thumbnail row above the composer: what the next message will send.
// Images only, at most four, each removable; the strip disappears when empty.

import { ImagePlus, X } from 'lucide-react'

import type { Attachment } from '../../api/desktop'
import { dimensions, shortBytes, useMediaUrl } from './mediaCache'

function Thumb({ item, onRemove }: { item: Attachment; onRemove: () => void }) {
  const src = useMediaUrl(item.rel_path, '')
  const meta = [dimensions(item.width, item.height), shortBytes(item.bytes)].filter(Boolean).join(' · ')
  return (
    <div className="relative flex-none">
      <div className="h-12 w-12 overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-canvas)]">
        {src ? (
          <img
            src={src}
            alt={item.name}
            title={`${item.name}${meta ? ` · ${meta}` : ''}`}
            className="h-full w-full object-cover"
          />
        ) : (
          <div className="flex h-full w-full items-center justify-center text-[var(--text-tertiary)]">
            <ImagePlus size={14} strokeWidth={1.5} />
          </div>
        )}
      </div>
      <button
        type="button"
        onClick={onRemove}
        aria-label={`Remove ${item.name}`}
        title="Remove image"
        className="absolute -top-1 -right-1 flex h-4 w-4 items-center justify-center rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--error-text)]"
      >
        <X size={9} strokeWidth={2} />
      </button>
    </div>
  )
}

export function AttachmentStrip({
  items,
  onRemove,
}: {
  items: Attachment[]
  onRemove: (id: string) => void
}) {
  if (items.length === 0) return null
  return (
    <div className="mb-1.5 flex flex-wrap items-center gap-1.5" aria-label="Attached images">
      {items.map((item) => (
        <Thumb key={item.id} item={item} onRemove={() => onRemove(item.id)} />
      ))}
      {items.length >= 4 ? (
        <span className="text-[10px] text-[var(--text-tertiary)]">4 image limit</span>
      ) : null}
    </div>
  )
}
