import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'

import { App } from './App'
import { applyTheme, uiStore } from './stores/ui'
import './styles/app.css'

// Apply the stored theme before the first paint so light mode never flashes dark.
applyTheme(uiStore.get().theme)

const root = document.getElementById('root')
if (!root) throw new Error('missing #root')

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
