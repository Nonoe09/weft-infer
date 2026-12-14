import { loadingStageKey, useI18n } from '../../i18n'

export function LoadingStrip({
  stage,
  progress,
  elapsedMs,
}: {
  stage: string
  progress: number
  elapsedMs: number
}) {
  const { t } = useI18n()
  const pct = Math.max(0, Math.min(100, progress))
  return (
    <div className="mt-2 rounded-[var(--radius-sm)] bg-[var(--amber-wash)] px-2 py-1.5">
      <div className="flex items-center justify-between gap-2 text-[10px] text-[var(--text-secondary)]">
        <span className="truncate text-[var(--amber)]">{t(loadingStageKey(stage))}</span>
        <span className="tnum flex-none">
          {Math.round(pct)}% · {(elapsedMs / 1000).toFixed(1)}s
        </span>
      </div>
      <div
        className="mt-1 h-1.5 overflow-hidden rounded-full bg-[var(--bg-elevated)]"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(pct)}
      >
        <div
          className="h-full rounded-full bg-[var(--amber)] transition-[width] duration-200"
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  )
}
