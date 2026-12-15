// Compact ranked catalog list with resumable downloads and recommended-config loading.
import { useState } from 'react'

import type { CatalogAdvice, Fit } from '../../api/desktop'
import { desktop } from '../../api/desktop'
import { Badge, Button } from '../../components/controls'
import { useI18n } from '../../i18n'
import { fmtBytes } from '../../lib/format'
import {
  downloadErrorText,
  hasSavedProgress,
  isActiveDownload,
  savedSize,
  type CatalogJob,
} from './useCatalogDownloads'

const FIT_TONE: Record<Fit, 'exact' | 'accent' | 'neutral'> = {
  recommended: 'exact',
  tiered_kv: 'accent',
  hybrid: 'accent',
  multi_node_pp: 'accent',
  insufficient: 'neutral',
}

const FIT_LABEL = {
  recommended: 'fits',
  tiered_kv: 'tiered KV',
  hybrid: 'hybrid',
  multi_node_pp: 'multi-node',
  insufficient: 'too big',
} as const

export function CatalogList({
  models,
  jobs,
  busy,
  onApply,
  onDownload,
  onCancel,
}: {
  models: CatalogAdvice[]
  jobs: Record<string, CatalogJob>
  busy: string
  onApply: (model: CatalogAdvice) => void
  onDownload: (model: CatalogAdvice) => void
  onCancel: (id: string) => void
}) {
  const { t } = useI18n()
  const [all, setAll] = useState(false)
  const tooBig = models.filter((m) => m.fit === 'insufficient').length
  const rows = models.filter((m) => all || m.fit !== 'insufficient')
  return (
    <div className="mt-3 min-w-0">
      <button
        type="button"
        onClick={() => setAll((value) => !value)}
        className="flex w-full min-w-0 items-center gap-2 text-left"
        title={t('Toggle models this target cannot run')}
      >
        <span className="text-[11px] font-medium text-[var(--text-primary)]">{t('All Compatible Models')}</span>
        <span className="ml-auto shrink-0 text-[10px] text-[var(--text-tertiary)]">
          {all ? t('hide too-big') : t('{n} too big', { n: tooBig })}
        </span>
      </button>
      <div className="scroll-y mt-1 max-h-[280px]">
        {rows.slice(0, all ? 40 : 10).map((model) => {
          const job = jobs[model.id]
          const errorText = downloadErrorText(job, t)
          const active = isActiveDownload(job)
          const resumable = hasSavedProgress(job)
          const pct = job && job.total_bytes > 0 ? Math.round((job.done_bytes / job.total_bytes) * 100) : 0
          return (
            <div key={model.id} className="loom-catalog-row">
              <div className="loom-catalog-main">
                <p className="truncate text-[12px] font-medium text-[var(--text-primary)]" title={model.name}>
                  {model.name}
                </p>
                <p className="truncate text-[10px] text-[var(--text-tertiary)]" title={model.note}>
                  {model.params_b.toFixed(1)}B · {model.quant} · {model.size_gb.toFixed(1)} GB
                  {model.recommended_ctx ? ` · ${Math.round(model.recommended_ctx / 1024)}K ctx` : ''}
                  {model.tok_per_s ? ` · ${model.tok_per_s.toFixed(1)} tok/s` : ''}
                </p>
                {active && job ? (
                  <div className="mt-1.5 flex min-w-0 items-center gap-2">
                    <div className="h-1 min-w-0 flex-1 overflow-hidden rounded-full bg-[var(--bg-wash)]">
                      <div className="h-full bg-[var(--accent)]" style={{ width: `${pct}%` }} />
                    </div>
                    <span className="tnum flex-none text-[10px] text-[var(--text-tertiary)]">
                      {fmtBytes(job.done_bytes)} · {fmtBytes(job.speed_bps)}/s
                    </span>
                  </div>
                ) : null}
                {errorText ? (
                  <p className="line-clamp-2 break-words text-[10px] text-[var(--error-text)]" title={errorText}>
                    {errorText}
                  </p>
                ) : null}
              </div>
              <div className="loom-catalog-actions">
                <Badge tone={FIT_TONE[model.fit]} className="whitespace-nowrap">
                  {t(FIT_LABEL[model.fit])}
                </Badge>
                {active && job ? (
                  <>
                    {job.remote ? null : (
                      <Button
                        variant="ghost"
                        onClick={() =>
                          void (job.status === 'paused'
                            ? desktop.models.download(model.id)
                            : desktop.models.pauseDownload(model.id))
                        }
                      >
                        {job.status === 'paused' ? t('Resume') : t('Pause')}
                      </Button>
                    )}
                    <Button variant="ghost" onClick={() => onCancel(model.id)}>
                      {t('Cancel')}
                    </Button>
                  </>
                ) : model.downloaded ? (
                  <Button variant="secondary" disabled={busy === model.id} onClick={() => onApply(model)}>
                    {busy === model.id ? t('Loading…') : t('Load recommended')}
                  </Button>
                ) : resumable && job ? (
                  <>
                    <Button
                      variant="secondary"
                      disabled={busy === model.id}
                      onClick={() => onDownload(model)}
                    >
                      {t('Resume download ({size})', { size: savedSize(job.done_bytes) })}
                    </Button>
                    <Button variant="ghost" onClick={() => onCancel(model.id)}>
                      {t('Clear partial')}
                    </Button>
                  </>
                ) : (
                  <Button
                    variant="ghost"
                    disabled={model.fit === 'insufficient' || busy === model.id}
                    onClick={() => onDownload(model)}
                  >
                    {t('Download')}
                  </Button>
                )}
              </div>
            </div>
          )
        })}
        {rows.length === 0 ? (
          <p className="px-2 py-2 text-[11px] text-[var(--text-tertiary)]">
            {t('No catalog entry fits this target.')}
          </p>
        ) : null}
      </div>
    </div>
  )
}
