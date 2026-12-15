// Layered Escape handling: overlays register their close callback when mounted, and only
// the topmost layer receives Escape. Nested popovers/dialogs therefore close one by one.

const stack: Array<() => void> = []
let bound = false

function onKey(event: KeyboardEvent): void {
  if (event.key !== 'Escape') return
  if (event.isComposing || event.keyCode === 229) return
  const top = stack[stack.length - 1]
  if (!top) return
  event.preventDefault()
  event.stopPropagation()
  top()
}

export function pushEscape(close: () => void): () => void {
  if (!bound && typeof window !== 'undefined') {
    bound = true
    window.addEventListener('keydown', onKey, true)
  }
  stack.push(close)
  let active = true
  return () => {
    if (!active) return
    active = false
    const index = stack.lastIndexOf(close)
    if (index >= 0) stack.splice(index, 1)
  }
}
