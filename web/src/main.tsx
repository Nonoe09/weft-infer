import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'

import { App } from './App'
import { initI18n } from './i18n'
import { applyTheme, uiStore } from './stores/ui'
import './styles/app.css'

// Apply the stored theme before the first paint so light mode never flashes dark.
initI18n()
applyTheme(uiStore.get().theme)

const root = document.getElementById('root')
if (!root) throw new Error('missing #root')

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
