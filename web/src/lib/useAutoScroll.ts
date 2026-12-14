// Shared conversation auto-scroll: ResizeObserver + rAF coalescing while pinned, immediate
// unpin on user upward scroll, and an explicit return-to-bottom action.
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type RefCallback } from 'react'

export interface AutoScrollApi<T extends HTMLElement> {
  scrollerRef: RefCallback<T>
  contentRef: RefCallback<HTMLDivElement>
  pinned: boolean
  showJump: boolean
  scrollToBottom: (smooth?: boolean) => void
  resetToBottom: () => void
}

export function useAutoScroll<T extends HTMLElement = HTMLDivElement>(
  sessionKey: string,
  revision?: unknown,
): AutoScrollApi<T> {
  const [scroller, setScroller] = useState<T | null>(null)
  const [content, setContent] = useState<HTMLDivElement | null>(null)
  const [pinned, setPinnedState] = useState(true)
  const pinnedRef = useRef(true)
  const rafRef = useRef<number | null>(null)
  const animRef = useRef(false)
  const lastTopRef = useRef(0)
  const touchYRef = useRef<number | null>(null)

  const scrollerRef = useCallback<RefCallback<T>>((node) => setScroller(node), [])
  const contentRef = useCallback<RefCallback<HTMLDivElement>>((node) => setContent(node), [])

  const setPinned = useCallback((next: boolean): void => {
    if (pinnedRef.current === next) return
    pinnedRef.current = next
    setPinnedState(next)
  }, [])

  const unpin = useCallback((): void => {
    animRef.current = false
    setPinned(false)
  }, [setPinned])

  const scheduleFollow = useCallback((): void => {
    if (rafRef.current !== null) return
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = null
      if (!pinnedRef.current || !scroller) return
      scroller.scrollTop = scroller.scrollHeight
      lastTopRef.current = scroller.scrollTop
    })
  }, [scroller])

  const scrollToBottom = useCallback(
    (smooth = false): void => {
      if (!scroller) return
      pinnedRef.current = true
      setPinnedState(true)
      if (smooth && typeof scroller.scrollTo === 'function') {
        animRef.current = true
        scroller.scrollTo({ top: scroller.scrollHeight, behavior: 'smooth' })
        window.setTimeout(() => {
          if (!pinnedRef.current || !scroller) return
          animRef.current = false
          scroller.scrollTop = scroller.scrollHeight
          lastTopRef.current = scroller.scrollTop
        }, 520)
      } else {
        animRef.current = false
        scroller.scrollTop = scroller.scrollHeight
        lastTopRef.current = scroller.scrollTop
      }
    },
    [scroller],
  )

  const resetToBottom = useCallback((): void => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current)
      rafRef.current = null
    }
    animRef.current = false
    pinnedRef.current = true
    setPinnedState(true)
    if (scroller) {
      scroller.scrollTop = scroller.scrollHeight
      lastTopRef.current = scroller.scrollTop
    }
  }, [scroller])

  // Session switches jump directly to the bottom without animating and re-pin.
  useLayoutEffect(() => {
    resetToBottom()
  }, [sessionKey, resetToBottom])

  useEffect(() => {
    if (!content || !scroller) return
    const observer = new ResizeObserver(() => {
      if (!pinnedRef.current) return
      // Follow synchronously in the layout callback so WebKit never paints a stale gap,
      // then coalesce any trailing growth through a single rAF.
      scroller.scrollTop = scroller.scrollHeight
      lastTopRef.current = scroller.scrollTop
      scheduleFollow()
    })
    observer.observe(content)
    // Initial mount with a populated transcript lands at the bottom right away.
    if (pinnedRef.current) scheduleFollow()
    return () => {
      observer.disconnect()
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current)
        rafRef.current = null
      }
    }
  }, [content, scroller, scheduleFollow])

  // Content mutations that do not change box size (e.g. same-height text growth) still
  // land at the bottom before the browser paints the next frame.
  useLayoutEffect(() => {
    if (!pinnedRef.current || !scroller) return
    scroller.scrollTop = scroller.scrollHeight
    lastTopRef.current = scroller.scrollTop
  }, [revision, scroller])

  useEffect(() => {
    if (!scroller) return
    const onScroll = (): void => {
      const top = scroller.scrollTop
      const gap = scroller.scrollHeight - top - scroller.clientHeight
      if (gap <= 24) {
        animRef.current = false
        setPinned(true)
        lastTopRef.current = top
        return
      }
      if (!animRef.current && top + 1 < lastTopRef.current) unpin()
      else if (!animRef.current && gap > 48) unpin()
      lastTopRef.current = top
    }
    const onWheel = (event: WheelEvent): void => {
      if (event.deltaY < 0) unpin()
    }
    const onTouchStart = (event: TouchEvent): void => {
      touchYRef.current = event.touches[0]?.clientY ?? null
    }
    const onTouchMove = (event: TouchEvent): void => {
      const y = event.touches[0]?.clientY
      if (y !== undefined && touchYRef.current !== null && y > touchYRef.current + 2) unpin()
    }
    scroller.addEventListener('scroll', onScroll, { passive: true })
    scroller.addEventListener('wheel', onWheel, { passive: true })
    scroller.addEventListener('touchstart', onTouchStart, { passive: true })
    scroller.addEventListener('touchmove', onTouchMove, { passive: true })
    return () => {
      scroller.removeEventListener('scroll', onScroll)
      scroller.removeEventListener('wheel', onWheel)
      scroller.removeEventListener('touchstart', onTouchStart)
      scroller.removeEventListener('touchmove', onTouchMove)
    }
  }, [scroller, scheduleFollow, setPinned, unpin])

  return {
    scrollerRef,
    contentRef,
    pinned,
    showJump: !pinned,
    scrollToBottom,
    resetToBottom,
  }
}
