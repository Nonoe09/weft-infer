import { createStore } from './createStore'

export type ViewId = 'workspace' | 'models' | 'cluster' | 'connect' | 'monitor'
export type Theme = 'dark' | 'light'
export type ToastKind = 'info' | 'success' | 'error'

export interface Toast {
  id: number
  kind: ToastKind
  message: string
}

export interface PreviewRequest {
  language: string
  source: string
}

export interface UiState {
  view: ViewId
  theme: Theme
  railCollapsed: boolean
  railNarrow: boolean
  sessionsOpen: boolean
  switcherOpen: boolean
  preview: PreviewRequest | null
  toasts: Toast[]
  previewOpen: boolean
}

const THEME_KEY = 'weft.console.theme'

function initialTheme(): Theme {
  const stored = localStorage.getItem(THEME_KEY)
  return stored === 'light' ? 'light' : 'dark'
}

function initialNarrow(): boolean {
  return window.matchMedia('(max-width: 1023px)').matches
}

export const uiStore = createStore<UiState>({
  view: 'workspace',
  theme: initialTheme(),
  railCollapsed: false,
  railNarrow: initialNarrow(),
  sessionsOpen: false,
  switcherOpen: false,
  preview: null,
  previewOpen: false,
  toasts: [],
})

let toastSeq = 0

export function applyTheme(theme: Theme): void {
  document.documentElement.dataset.theme = theme
  localStorage.setItem(THEME_KEY, theme)
}

export const ui = {
  setView: (view: ViewId): void => uiStore.set((s) => ({ ...s, view })),
  toggleTheme: (): void =>
    uiStore.set((s) => {
      const theme: Theme = s.theme === 'dark' ? 'light' : 'dark'
      applyTheme(theme)
      return { ...s, theme }
    }),
  toggleRail: (): void => uiStore.set((s) => ({ ...s, railCollapsed: !s.railCollapsed })),
  setNarrow: (narrow: boolean): void => uiStore.set((s) => ({ ...s, railNarrow: narrow })),
  setSessionsOpen: (open: boolean): void => uiStore.set((s) => ({ ...s, sessionsOpen: open })),
  openSwitcher: (open: boolean): void => uiStore.set((s) => ({ ...s, switcherOpen: open })),
  openPreview: (request: PreviewRequest | null): void =>
    uiStore.set((s) => ({ ...s, preview: request, previewOpen: request !== null })),
  togglePreview: (): void => uiStore.set((s) => ({ ...s, previewOpen: !s.previewOpen })),
  toast: (message: string, kind: ToastKind = 'info'): void =>
    uiStore.set((s) => ({
      ...s,
      toasts: [...s.toasts, { id: ++toastSeq, kind, message }].slice(-4),
    })),
  dismissToast: (id: number): void =>
    uiStore.set((s) => ({ ...s, toasts: s.toasts.filter((t) => t.id !== id) })),
}
