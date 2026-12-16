import { ChevronDown, Loader2, Power, RefreshCw } from 'lucide-react'
import { Fragment, useState } from 'react'

import { Badge, Button, Card, SectionTitle } from '../../components/controls'
import { HybridStatus } from '../../components/HybridStatus'
import { EmptyState } from '../../components/feedback'
import { useI18n, loadingStageKey } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { catalogStore, refreshCatalog, unloadModel } from '../../stores/catalog'
import { telemetryStore } from '../../stores/telemetry'
import { fmtBytes, fmtInt } from '../../lib/format'
import { loadAdjustmentSummary, loadFailureAdvice } from '../../lib/loadAdvice'
import { LoadOptions } from './LoadOptions'

const LOAD_STAGES = ['unloading', 'reading_weights', 'allocating_vram', 'warming_up', 'ready'] as const

export function LocalModels() {
  const { models, loading, error, offline, busyModel, progress } = useStore(catalogStore)
  const telemetry = useStore(telemetryStore)
  const { t } = useI18n()
  const [expanded, setExpanded] = useState('')
  const current = telemetry.data?.model ?? ''
  const phase = telemetry.data?.state.phase ?? 'empty'
  const lp = progress ?? telemetry.data?.loading ?? null
  const stage = lp?.stage ?? telemetry.data?.state.loading_stage ?? ''
  const lastError = telemetry.data?.state.last_error ?? ''
  const swapping = lp?.active === true || phase === 'loading'
  const pct = Math.max(0, Math.min(100, lp?.progress ?? 0))
  const elapsed = ((lp?.elapsed_ms ?? 0) / 1000).toFixed(1)
  const adjustmentNote = phase === 'ready' ? loadAdjustmentSummary(telemetry.data?.context) : ''

  return (
    <Card className="min-w-0 p-3 sm:p-4">
      <SectionTitle
        right={
          <Button
            variant="ghost"
            onClick={() => void refreshCatalog()}
            title={t('Rescan models-dir')}
            aria-label={t('Rescan models-dir')}
            icon={<RefreshCw size={12} strokeWidth={1.5} className={loading ? 'animate-spin' : ''} />}
          >
            {t('rescan')}
          </Button>
        }
      >
        {t('Local checkpoints')}
      </SectionTitle>

      {error && !offline ? <p className="mb-2 text-[11px] text-[var(--error-text)]">{error}</p> : null}
      {swapping ? (
        <div className="mb-3 min-w-0 rounded-[var(--radius-sm)] bg-[var(--bg-wash)] px-2.5 py-2 text-[11px] text-[var(--text-secondary)]">
          <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
            <Loader2 size={12} strokeWidth={1.5} className="animate-spin text-[var(--amber)]" />
            <span className="truncate font-medium text-[var(--text-primary)]">
              {lp?.target_model || t('model swap')}
            </span>
            <span className="tnum ml-auto text-[10px] text-[var(--text-secondary)]">
              {t(loadingStageKey(stage))} · {Math.round(pct)}% · {elapsed}s
            </span>
          </div>
          <div
            className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-[var(--bg-elevated)]"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(pct)}
            aria-label={t('model swap')}
          >
            <div
              className="h-full rounded-full bg-[var(--amber)] transition-[width] duration-200"
              style={{ width: `${pct}%` }}
            />
          </div>
          <div className="mt-1.5 flex flex-wrap items-center gap-1">
            {LOAD_STAGES.map((step) => (
              <span
                key={step}
                className={`rounded-full px-1.5 py-0.5 text-[10px] ${
                  stage === step
                    ? 'bg-[var(--amber-wash)] text-[var(--amber)]'
                    : 'text-[var(--text-tertiary)]'
                }`}
              >
                {t(loadingStageKey(step))}
              </span>
            ))}
            <span className="ml-auto text-[10px] text-[var(--text-tertiary)]">
              {t('inference returns 503 meanwhile')}
            </span>
          </div>
        </div>
      ) : null}
      {phase === 'failed' && lastError ? (
        <div className="mb-2 rounded-[var(--radius-sm)] bg-[var(--badge-error-bg)] px-2.5 py-2 text-[11px] break-words text-[var(--error-text)]">
          <p>{t('load failed: {error}', { error: lastError })}</p>
          <p className="mt-1 opacity-80">{loadFailureAdvice(lastError)}</p>
        </div>
      ) : null}
      {phase === 'ready' && adjustmentNote ? (
        <p
          data-testid="load-adjustments"
          className="mb-2 rounded-[var(--radius-sm)] bg-[var(--amber-wash)] px-2.5 py-2 text-[11px] text-[var(--amber)]"
        >
          {t('Applied: {note}', { note: adjustmentNote })}
        </p>
      ) : null}
      {phase === 'ready' && telemetry.data?.kv.tiering ? (
        <p
          data-testid="kv-tiering-active"
          className="mb-2 rounded-[var(--radius-sm)] bg-[var(--amber-wash)] px-2.5 py-2 text-[11px] text-[var(--amber)]"
        >
          {t('Tiered KV active: cold KV blocks spill to host RAM / NVMe')}
        </p>
      ) : null}
      {phase === 'ready' ? (
        <div className="mb-2">
          <HybridStatus offload={telemetry.data?.offload} />
        </div>
      ) : null}

      {models.length === 0 && !loading ? (
        <EmptyState
          title={t('No checkpoints discovered')}
          body={t(
            'Start weft serve with --models-dir pointing at a directory of .gguf files or HuggingFace model folders (config.json + weights).',
          )}
        />
      ) : (
        <div className="loom-table-wrap scroll-y max-h-[480px]">
          <table className="loom-table loom-rtable">
            <thead className="sticky top-0 z-10 bg-[var(--bg-surface)]">
              <tr>
                <th scope="col">{t('model')}</th>
                <th scope="col">{t('type')}</th>
                <th scope="col">{t('quant')}</th>
                <th scope="col" className="text-right">{t('layers')}</th>
                <th scope="col" className="text-right">{t('size')}</th>
                <th scope="col">{t('state')}</th>
                <th scope="col" className="text-right"><span className="sr-only">{t('actions')}</span></th>
              </tr>
            </thead>
            <tbody>
              {models.map((model) => {
                const isCurrent = telemetry.data?.state.loaded === true && model.id === current
                const open = expanded === model.id
                return (
                  <Fragment key={model.id}>
                    <tr className="loom-rrow">
                      <td className="loom-col-grow" title={model.path}>
                        {model.id}
                      </td>
                      <td className="loom-col-nowrap text-[var(--text-secondary)]">
                        {model.model_type || '—'}
                        <span className="ml-1.5 text-[10px] text-[var(--text-tertiary)]">
                          {model.chat_template}
                        </span>
                      </td>
                      <td className="loom-col-nowrap text-[var(--text-secondary)]">{model.quant}</td>
                      <td className="loom-col-nowrap tnum text-right text-[var(--text-secondary)]">
                        {fmtInt(model.num_layers)}
                      </td>
                      <td className="loom-col-nowrap tnum text-right text-[var(--text-secondary)]">
                        {fmtBytes(model.size_bytes)}
                      </td>
                      <td className="loom-col-nowrap">
                        {isCurrent ? (
                          <Badge tone="exact">{t('loaded')}</Badge>
                        ) : model.loaded ? (
                          <Badge tone="approx">{t('stale')}</Badge>
                        ) : (
                          <Badge>{t('idle')}</Badge>
                        )}
                      </td>
                      <td className="loom-col-actions">
                        {isCurrent ? (
                          <Button
                            variant="danger"
                            disabled={busyModel.length > 0 || swapping}
                            aria-label={t('Unload {id}', { id: model.id })}
                            onClick={() => void unloadModel()}
                            icon={<Power size={11} strokeWidth={1.5} />}
                          >
                            {t('Unload')}
                          </Button>
                        ) : (
                          <Button
                            variant="secondary"
                            disabled={busyModel.length > 0 || swapping || !model.config_ok}
                            aria-label={t(open ? 'Hide load options for {id}' : 'Show load options for {id}', {
                              id: model.id,
                            })}
                            aria-expanded={open}
                            onClick={() => setExpanded(open ? '' : model.id)}
                            icon={
                              <ChevronDown
                                size={11}
                                strokeWidth={1.5}
                                className="transition-transform"
                                style={{ transform: open ? 'rotate(180deg)' : 'none' }}
                              />
                            }
                          >
                            {busyModel === model.path ? t('Loading…') : t('Load')}
                          </Button>
                        )}
                      </td>
                    </tr>
                    {open ? (
                      <tr className="loom-rexpand">
                        <td colSpan={7} className="p-0">
                          <LoadOptions model={model} onDone={() => setExpanded('')} />
                        </td>
                      </tr>
                    ) : null}
                  </Fragment>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  )
}
