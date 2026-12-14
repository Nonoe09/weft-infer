// Minimal full-screen image viewer: no library, no animation framework, one overlay.
// Escape or a click on the backdrop closes it; the image is capped to the viewport.

import { useEffect } from 'react'

import { shortBytes, fileName } from '../features/desktop/mediaCache'
import { useI18n } from '../i18n'

export interface LightboxImage {
  src: string
  caption: string
  name: string
  bytes: number
}

export function MediaLightbox({ image, onClose }: { image: LightboxImage | null; onClose: () => void }) {
  const { t } = useI18n()
  useEffect(() => {
    if (!image) return
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        event.preventDefault()
        onClose()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [image, onClose])

  if (!image) return null
  const meta = [image.caption, shortBytes(image.bytes)].filter(Boolean).join(' · ')
  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={t('Image preview')}
      className="fixed inset-0 z-[60] flex flex-col items-center justify-center gap-2 bg-black/85 p-4"
      onClick={onClose}
    >
      <img
        src={image.src}
        alt={image.name}
        onClick={(event) => event.stopPropagation()}
        className="max-h-[82vh] max-w-full rounded-[var(--radius-md)] object-contain shadow-[var(--shadow-overlay)]"
      />
      <p
        className="max-w-[90vw] truncate text-center font-mono text-[11px] text-white/70"
        onClick={(event) => event.stopPropagation()}
      >
        {fileName(image.name)} {meta ? `· ${meta}` : ''}
      </p>
      <button
        type="button"
        onClick={onClose}
        className="rounded-full border border-white/30 px-3 py-1 text-[11px] text-white/80 hover:bg-white/10"
      >
        {t('Close (Esc)')}
      </button>
    </div>
  )
}
