import { X } from 'lucide-react'
import { useEffect, type ReactNode } from 'react'

import { ui, uiStore } from '../stores/ui'
import { useStore } from '../stores/createStore'
import { useI18n } from '../i18n'

export function EmptyState({
  title,
  body,
  action,
  icon,
}: {
  title: string
  body: string
  action?: ReactNode
  icon?: ReactNode
}) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 rounded-[var(--radius-md)] bg-[var(--bg-wash)] px-6 py-10 text-center">
      {icon ? <div className="text-[var(--text-tertiary)]">{icon}</div> : null}
      <p className="text-[13px] font-medium text-[var(--text-primary)]">{title}</p>
      <p className="max-w-[420px] text-[12px] leading-relaxed text-[var(--text-secondary)]">{body}</p>
      {action ? <div className="mt-2">{action}</div> : null}
    </div>
  )
}

export function ErrorBanner({
  message,
  onRetry,
}: {
  message: string
  onRetry?: () => void
}) {
  const { t } = useI18n()
  if (!message) return null
  return (
    <div className="flex items-start gap-2 rounded-[var(--radius-sm)] bg-[var(--badge-error-bg)] px-3 py-2">
      <span className="mt-[3px] h-1.5 w-1.5 flex-none rounded-full bg-[var(--error)]" />
      <p className="flex-1 text-[12px] leading-relaxed text-[var(--text-primary)]">{message}</p>
      {onRetry ? (
        <button
          type="button"
          onClick={onRetry}
          className="text-[11px] font-medium text-[var(--text-secondary)] underline underline-offset-2 hover:text-[var(--text-primary)]"
        >
          {t('retry')}
        </button>
      ) : null}
    </div>
  )
}

export function Skeleton({ className = '' }: { className?: string }) {
  return <div className={`animate-pulse rounded-[var(--radius-sm)] bg-[var(--bg-elevated)] ${className}`} />
}

const TOAST_TONE: Record<string, string> = {
  info: 'border-[var(--border-strong)]',
  success: 'border-[var(--exact)]',
  error: 'border-[var(--error)]',
}

export function Toasts() {
  const { toasts } = useStore(uiStore)
  const { t } = useI18n()
  useEffect(() => {
    if (toasts.length === 0) return
    const timers = toasts.map((toast) =>
      window.setTimeout(
        () => ui.dismissToast(toast.id),
        toast.duration ?? (toast.kind === 'error' ? 4500 : toast.action ? 5000 : 2600),
      ),
    )
    return () => timers.forEach((timer) => window.clearTimeout(timer))
  }, [toasts])

  return (
    <div
      className="pointer-events-none fixed right-3 bottom-3 z-50 flex w-[min(300px,calc(100vw-24px))] flex-col gap-1.5"
      role="status"
      aria-live="polite"
    >
      {toasts.map((toast) => (
        <div
          key={toast.id}
          className={`pointer-events-auto flex items-start gap-2 rounded-[var(--radius-sm)] border bg-[var(--bg-elevated)] px-2.5 py-1.5 shadow-[var(--shadow-overlay)] ${TOAST_TONE[toast.kind] ?? ''}`}
        >
          <p className="line-clamp-2 min-w-0 flex-1 break-words text-[11.5px] leading-snug">{toast.message}</p>
          {toast.action ? (
            <button
              type="button"
              onClick={() => {
                toast.action?.onClick()
                ui.dismissToast(toast.id)
              }}
              className="flex-none rounded-[var(--radius-sm)] bg-[var(--bg-wash)] px-2 py-1 text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-surface)]"
            >
              {toast.action.label}
            </button>
          ) : null}
          <button
            type="button"
            aria-label={t('Close')}
            title={t('Close')}
            onClick={() => ui.dismissToast(toast.id)}
            className="text-[var(--text-tertiary)] hover:text-[var(--text-primary)]"
          >
            <X size={13} strokeWidth={1.5} />
          </button>
        </div>
      ))}
    </div>
  )
}
