import { ChevronDown, Loader2, Power, RefreshCw } from 'lucide-react'
import { Fragment, useState } from 'react'

import { Badge, Button, Card, SectionTitle } from '../../components/controls'
import { EmptyState } from '../../components/feedback'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { catalogStore, refreshCatalog, unloadModel } from '../../stores/catalog'
import { telemetryStore } from '../../stores/telemetry'
import { fmtBytes, fmtInt } from '../../lib/format'
import { LoadOptions } from './LoadOptions'

const LOAD_STAGES = ['draining', 'loading_weights', 'building_kv', 'ready'] as const

export function LocalModels() {
  const { models, loading, error, busyModel } = useStore(catalogStore)
  const telemetry = useStore(telemetryStore)
  const { t } = useI18n()
  const [expanded, setExpanded] = useState('')
  const current = telemetry.data?.model ?? ''
  const phase = telemetry.data?.state.phase ?? 'empty'
  const stage = telemetry.data?.state.loading_stage ?? ''
  const lastError = telemetry.data?.state.last_error ?? ''
  const swapping = phase === 'loading'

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

      {error ? <p className="mb-2 text-[11px] text-[var(--error-text)]">{error}</p> : null}
      {swapping ? (
        <div className="mb-3 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 rounded-[var(--radius-sm)] bg-[var(--bg-wash)] px-2.5 py-2 text-[11px] text-[var(--text-secondary)]">
          <Loader2 size={12} strokeWidth={1.5} className="animate-spin" />
          <span>{t('model swap')}</span>
          <span className="flex flex-wrap items-center gap-1">
            {LOAD_STAGES.map((step) => (
              <span
                key={step}
                className={`rounded-full px-1.5 py-0.5 text-[10px] ${
                  stage === step
                    ? 'bg-[var(--bg-elevated)] text-[var(--text-primary)]'
                    : 'text-[var(--text-tertiary)]'
                }`}
              >
                {t(step)}
              </span>
            ))}
          </span>
          <span className="ml-auto text-[10px] text-[var(--text-tertiary)]">
            {t('inference returns 503 meanwhile')}
          </span>
        </div>
      ) : null}
      {phase === 'failed' && lastError ? (
        <p className="mb-2 rounded-[var(--radius-sm)] bg-[var(--badge-error-bg)] px-2.5 py-2 text-[11px] break-words text-[var(--error-text)]">
          {t('load failed: {error}', { error: lastError })}
        </p>
      ) : null}

      {models.length === 0 && !loading ? (
        <EmptyState
          title={t('No checkpoints discovered')}
          body={t(
            'Start weft serve with --models-dir pointing at a directory whose children are HuggingFace model folders (config.json + weights).',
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
