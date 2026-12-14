import { createStore } from './createStore'

export type ViewId = 'workspace' | 'models' | 'cluster' | 'connect' | 'monitor'
export type Theme = 'light' | 'dark' | 'system'
export type ToastKind = 'info' | 'success' | 'error'

export interface ToastAction {
  label: string
  onClick: () => void
}

export interface Toast {
  id: number
  kind: ToastKind
  message: string
  action?: ToastAction
  duration?: number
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
  const forced = new URLSearchParams(window.location.search).get('theme')
  if (forced === 'light' || forced === 'dark' || forced === 'system') return forced
  const stored = localStorage.getItem(THEME_KEY)
  return stored === 'light' || stored === 'dark' || stored === 'system' ? stored : 'system'
}

function initialNarrow(): boolean {
  return window.matchMedia('(max-width: 1023px)').matches
}

function initialView(): ViewId {
  const view = new URLSearchParams(window.location.search).get('view')
  return view === 'models' || view === 'cluster' || view === 'connect' || view === 'monitor' ? view : 'workspace'
}

export const uiStore = createStore<UiState>({
  view: initialView(),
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

function resolved(theme: Theme): 'light' | 'dark' {
  if (theme !== 'system') return theme
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
}

let systemBound = false

export function applyTheme(theme: Theme): void {
  document.documentElement.dataset.theme = resolved(theme)
  localStorage.setItem(THEME_KEY, theme)
  if (!systemBound) {
    systemBound = true
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
      if (uiStore.get().theme === 'system') applyTheme('system')
    })
  }
}

export const ui = {
  setView: (view: ViewId): void => uiStore.set((s) => ({ ...s, view })),
  toggleTheme: (): void =>
    uiStore.set((s) => {
      const order: Theme[] = ['light', 'dark', 'system']
      const theme = order[(order.indexOf(s.theme) + 1) % order.length]!
      applyTheme(theme)
      return { ...s, theme }
    }),
  setTheme: (theme: Theme): void =>
    uiStore.set((s) => {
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
  toast: (
    message: string,
    kind: ToastKind = 'info',
    options?: { action?: ToastAction; duration?: number },
  ): void =>
    uiStore.set((s) => ({
      ...s,
      toasts: [
        ...s.toasts,
        {
          id: ++toastSeq,
          kind,
          message,
          action: options?.action,
          duration: options?.duration,
        },
      ].slice(-4),
    })),
  dismissToast: (id: number): void =>
    uiStore.set((s) => ({ ...s, toasts: s.toasts.filter((t) => t.id !== id) })),
}
