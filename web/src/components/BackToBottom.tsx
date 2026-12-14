// Restrained "Back to bottom" capsule anchored above the right edge of the composer dock.
import { ArrowDown } from 'lucide-react'
import { useLayoutEffect, useRef, useState, type CSSProperties } from 'react'

import { useI18n } from '../i18n'

export function BackToBottom({
  visible,
  active,
  onClick,
}: {
  visible: boolean
  active: boolean
  onClick: () => void
}) {
  const { t } = useI18n()
  const ref = useRef<HTMLButtonElement>(null)
  const [style, setStyle] = useState<CSSProperties>({ right: 24, bottom: 164 })

  useLayoutEffect(() => {
    if (!visible) return
    const measure = (): void => {
      const dock = document.querySelector<HTMLElement>('.loom-dock')
      const button = ref.current
      if (!dock || !button) return
      const dockRect = dock.getBoundingClientRect()
      const width = button.offsetWidth || 132
      const left = Math.min(
        window.innerWidth - width - 12,
        Math.max(12, dockRect.right - width - 2),
      )
      const top = Math.max(8, dockRect.top - button.offsetHeight - 10)
      setStyle({ position: 'fixed', left, top, right: 'auto', bottom: 'auto' })
    }
    measure()
    const dock = document.querySelector<HTMLElement>('.loom-dock')
    const observer = dock ? new ResizeObserver(measure) : null
    if (dock && observer) observer.observe(dock)
    window.addEventListener('resize', measure)
    return () => {
      observer?.disconnect()
      window.removeEventListener('resize', measure)
    }
  }, [visible])

  if (!visible) return null
  return (
    <button
      ref={ref}
      type="button"
      style={style}
      onClick={onClick}
      className={`back-to-bottom${active ? ' is-active' : ''}`}
      aria-label={t('Back to bottom')}
      title={t('Back to bottom')}
    >
      {t('Back to bottom')}
      <ArrowDown size={12} strokeWidth={1.7} />
    </button>
  )
}
