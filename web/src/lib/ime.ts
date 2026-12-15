// Shared IME guard: never submit/close on Enter/Escape while a Chinese/Japanese input
// method is composing a candidate. On WKWebView `compositionend` can fire just before the
// Enter keydown, so also ignore keys for a short grace window after composition ends.

export interface KeyEventLike {
  keyCode?: number
  isComposing?: boolean
  nativeEvent?: { isComposing?: boolean; keyCode?: number }
}

const COMPOSITION_END_GRACE_MS = 100
let lastCompositionEndAt = 0

export function markCompositionEnd(): void {
  lastCompositionEndAt = Date.now()
}

export function isImeComposing(event: KeyEventLike): boolean {
  if (Date.now() - lastCompositionEndAt < COMPOSITION_END_GRACE_MS) return true
  const native = event.nativeEvent
  return Boolean(
    event.isComposing ||
      event.keyCode === 229 ||
      native?.isComposing ||
      native?.keyCode === 229,
  )
}
