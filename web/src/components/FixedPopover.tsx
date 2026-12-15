// Viewport-aware fixed popover. Rendered through a portal so overflow:hidden ancestors
// never clip it; all four edges are clamped to an 8px viewport margin.
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode, type RefObject } from 'react'
import { createPortal } from 'react-dom'

import { pushEscape } from '../lib/overlay'

const MARGIN = 8

export interface FixedPopoverProps {
  open: boolean
  anchor: RefObject<HTMLElement | null>
  onClose: () => void
  width?: number
  align?: 'left' | 'right'
  prefer?: 'top' | 'bottom'
  label?: string
  className?: string
  children: ReactNode
}

export function FixedPopover({
  open,
  anchor,
  onClose,
  width = 320,
  align = 'right',
  prefer = 'bottom',
  label,
  className = '',
  children,
}: FixedPopoverProps) {
  const panel = useRef<HTMLDivElement>(null)
  const onCloseRef = useRef(onClose)
  onCloseRef.current = onClose
  const [pos, setPos] = useState<{ left: number; top: number; width: number; maxHeight: number } | null>(null)
  const [tick, setTick] = useState(0)

  useLayoutEffect(() => {
    if (!open) {
      setPos(null)
      return
    }
    const node = panel.current
    const trigger = anchor.current
    if (!node || !trigger) return
    const place = (): void => {
      const t = trigger.getBoundingClientRect()
      const r = node.getBoundingClientRect()
      const vw = window.innerWidth
      const vh = window.innerHeight
      const w = Math.min(width, vw - MARGIN * 2)
      const h = Math.min(r.height, vh - MARGIN * 2)
      let left = align === 'left' ? t.left : t.right - w
      left = Math.min(Math.max(left, MARGIN), vw - MARGIN - w)
      let top = prefer === 'top' ? t.top - 6 - h : t.bottom + 6
      if (prefer === 'bottom' && top + h > vh - MARGIN) top = t.top - 6 - h
      if (prefer === 'top' && top < MARGIN) top = t.bottom + 6
      top = Math.min(Math.max(top, MARGIN), vh - MARGIN - h)
      const next = { left: Math.round(left), top: Math.round(top), width: Math.round(w), maxHeight: vh - MARGIN * 2 }
      setPos((old) =>
        old && old.left === next.left && old.top === next.top && old.width === next.width && old.maxHeight === next.maxHeight
          ? old
          : next,
      )
    }
    place()
    const bump = (): void => setTick((value) => value + 1)
    window.addEventListener('resize', bump)
    window.addEventListener('scroll', bump, true)
    return () => {
      window.removeEventListener('resize', bump)
      window.removeEventListener('scroll', bump, true)
    }
  }, [open, anchor, width, align, prefer, tick])

  useEffect(() => {
    if (!open) return
    const node = panel.current
    if (!node || typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(() => setTick((value) => value + 1))
    observer.observe(node)
    return () => observer.disconnect()
  }, [open])

  useEffect(() => {
    if (!open) return
    const down = (event: PointerEvent): void => {
      const target = event.target as Node
      if (panel.current?.contains(target) || anchor.current?.contains(target)) return
      onCloseRef.current()
    }
    document.addEventListener('pointerdown', down)
    const popEscape = pushEscape(() => onCloseRef.current())
    return () => {
      document.removeEventListener('pointerdown', down)
      popEscape()
    }
  }, [open, anchor])

  if (!open) return null
  return createPortal(
    <div
      ref={panel}
      role="dialog"
      aria-label={label}
      className={`loom-fixed-pop ${className}`}
      style={{
        position: 'fixed',
        zIndex: 80,
        left: pos?.left ?? 0,
        top: pos?.top ?? 0,
        width: pos?.width ?? width,
        maxWidth: `calc(100vw - ${MARGIN * 2}px)`,
        maxHeight: pos?.maxHeight ?? `calc(100vh - ${MARGIN * 2}px)`,
        overflowY: 'auto',
        visibility: pos ? 'visible' : 'hidden',
      }}
    >
      {children}
    </div>,
    document.body,
  )
}
