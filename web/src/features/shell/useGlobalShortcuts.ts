// Global desktop shortcuts: Cmd/Ctrl+N creates a fresh session and focuses the dock,
// Cmd/Ctrl+K toggles the model switcher. Never fires while an IME is composing.
import { useEffect } from 'react'

import { isImeComposing } from '../../lib/ime'
import { chat } from '../../stores/chat'
import { caps, newSession } from '../../stores/desktop'
import { ui, uiStore } from '../../stores/ui'

export function useGlobalShortcuts(): void {
  useEffect(() => {
    const onKey = (event: KeyboardEvent): void => {
      if (isImeComposing(event)) return
      const mod = event.metaKey || event.ctrlKey
      if (!mod) return
      const key = event.key.toLowerCase()
      if (key === 'k') {
        event.preventDefault()
        ui.openSwitcher(!uiStore.get().switcherOpen)
      } else if (key === 'n') {
        event.preventDefault()
        ui.setView('workspace')
        if (caps.isDesktop) {
          void newSession().then(() => window.dispatchEvent(new Event('weft:focus-composer')))
        } else {
          chat.newSession()
          window.requestAnimationFrame(() => window.dispatchEvent(new Event('weft:focus-composer')))
        }
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
}
