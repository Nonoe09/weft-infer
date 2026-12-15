// Shared IME guard: never submit/close on Enter/Escape while a Chinese/Japanese input
// method is composing a candidate.

export interface KeyEventLike {
  keyCode?: number
  isComposing?: boolean
  nativeEvent?: { isComposing?: boolean; keyCode?: number }
}

export function isImeComposing(event: KeyEventLike): boolean {
  const native = event.nativeEvent
  return Boolean(
    event.isComposing ||
      event.keyCode === 229 ||
      native?.isComposing ||
      native?.keyCode === 229,
  )
}
