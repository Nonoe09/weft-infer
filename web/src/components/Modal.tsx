import { X } from 'lucide-react'
import { useEffect, useId, useRef, type ReactNode } from 'react'

import { t } from '../i18n'
import { pushEscape } from '../lib/overlay'

const FOCUSABLE =
  'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])'

export function Modal({
  open,
  title,
  onClose,
  children,
  footer,
  width = 420,
}: {
  open: boolean
  title: string
  onClose: () => void
  children: ReactNode
  footer?: ReactNode
  width?: number
}) {
  const dialog = useRef<HTMLDivElement>(null)
  const titleId = useId()
  // Keep the latest close handler without re-running focus setup on every render.
  const closeRef = useRef(onClose)
  closeRef.current = onClose

  useEffect(() => {
    if (!open) return
    const popEscape = pushEscape(() => closeRef.current())
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null
    const node = dialog.current
    const focusables = (): HTMLElement[] =>
      node
        ? Array.from(node.querySelectorAll<HTMLElement>(FOCUSABLE)).filter(
            (element) => element.offsetParent !== null,
          )
        : []

    const frame = window.requestAnimationFrame(() => {
      const preferred =
        node?.querySelector<HTMLElement>('[autofocus], input, textarea, select') ?? focusables()[0]
      preferred?.focus()
    })

    const onKey = (event: KeyboardEvent): void => {
      if (event.key !== 'Tab') return
      const items = focusables()
      if (items.length === 0) return
      const first = items[0]!
      const last = items[items.length - 1]!
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault()
        last.focus()
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault()
        first.focus()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => {
      window.cancelAnimationFrame(frame)
      window.removeEventListener('keydown', onKey)
      popEscape()
      previous?.focus()
    }
  }, [open])

  if (!open) return null
  return (
    <div
      className="fixed inset-0 z-40 flex items-center justify-center overflow-y-auto bg-black/50 p-3"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose()
      }}
    >
      <div
        ref={dialog}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        style={{ width, maxWidth: 'calc(100vw - 24px)', maxHeight: 'calc(100dvh - 24px)', display: 'flex', flexDirection: 'column' }}
        className="panel rounded-[var(--radius-lg)] shadow-[var(--shadow-overlay)]"
      >
        <div className="flex h-10 flex-none items-center justify-between gap-3 border-b border-[var(--border-subtle)] px-3">
          <h2 id={titleId} className="truncate text-[12px] font-medium">
            {title}
          </h2>
          <button
            type="button"
            aria-label={t('Close dialog')}
            title={t('Close (Esc)')}
            onClick={onClose}
            className="rounded-[4px] p-1 text-[var(--text-tertiary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
          >
            <X size={14} strokeWidth={1.5} />
          </button>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto p-3">{children}</div>
        {footer ? (
          <div className="flex flex-none flex-wrap justify-end gap-2 border-t border-[var(--border-subtle)] px-3 py-2">
            {footer}
          </div>
        ) : null}
      </div>
    </div>
  )
}
