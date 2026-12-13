import { ChevronDown, Loader2, Power, RefreshCw } from 'lucide-react'
import { Fragment, useState } from 'react'

import { Badge, Button, Card, SectionTitle } from '../../components/controls'
import { EmptyState } from '../../components/feedback'
import { useStore } from '../../stores/createStore'
import { catalogStore, refreshCatalog, unloadModel } from '../../stores/catalog'
import { telemetryStore } from '../../stores/telemetry'
import { fmtBytes, fmtInt } from '../../lib/format'
import { LoadOptions } from './LoadOptions'

const LOAD_STAGES = ['draining', 'loading_weights', 'building_kv', 'ready'] as const

export function LocalModels() {
  const { models, loading, error, busyModel } = useStore(catalogStore)
  const telemetry = useStore(telemetryStore)
  const [expanded, setExpanded] = useState('')
  const current = telemetry.data?.model ?? ''
  const phase = telemetry.data?.state.phase ?? 'empty'
  const stage = telemetry.data?.state.loading_stage ?? ''
  const lastError = telemetry.data?.state.last_error ?? ''
  const swapping = phase === 'loading'

  return (
    <Card className="p-3">
      <SectionTitle
        right={
          <Button variant="ghost" onClick={() => void refreshCatalog()} title="Rescan models-dir" aria-label="Rescan models-dir" icon={<RefreshCw size={12} strokeWidth={1.5} className={loading ? 'animate-spin' : ''} />}>
            rescan
          </Button>
        }
      >
        Local checkpoints
      </SectionTitle>

      {error ? <p className="mb-2 text-[11px] text-[var(--error-text)]">{error}</p> : null}
      {swapping ? (
        <p className="mb-2 flex flex-wrap items-center gap-x-2 gap-y-1 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 py-1.5 text-[11px] text-[var(--text-secondary)]">
          <Loader2 size={12} strokeWidth={1.5} className="animate-spin" />
          model swap
          <span className="flex flex-wrap items-center gap-1">
            {LOAD_STAGES.map((step) => (
              <span
                key={step}
                className={`rounded-[3px] px-1 text-[10px] ${
                  stage === step
                    ? 'bg-[var(--bg-elevated)] text-[var(--text-primary)]'
                    : 'text-[var(--text-tertiary)]'
                }`}
              >
                {step}
              </span>
            ))}
          </span>
          <span className="ml-auto text-[10px] text-[var(--text-tertiary)]">inference returns 503 meanwhile</span>
        </p>
      ) : null}
      {phase === 'failed' && lastError ? (
        <p className="mb-2 rounded-[var(--radius-sm)] border border-[var(--error)] bg-[var(--badge-error-bg)] px-2 py-1.5 text-[11px] break-words text-[var(--error-text)]">
          load failed: {lastError}
        </p>
      ) : null}

      {models.length === 0 && !loading ? (
        <EmptyState
          title="No checkpoints discovered"
          body="Start weft serve with --models-dir pointing at a directory whose children are HuggingFace model folders (config.json + weights)."
        />
      ) : (
        <div className="max-h-[460px] overflow-auto">
          <table className="w-full border-collapse text-left text-[12px]">
            <thead className="sticky top-0 z-10 bg-[var(--bg-surface)]">
              <tr className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">
                <th scope="col" className="border-b border-[var(--border-subtle)] py-1.5 pr-2 font-medium">model</th>
                <th scope="col" className="border-b border-[var(--border-subtle)] py-1.5 pr-2 font-medium">type</th>
                <th scope="col" className="border-b border-[var(--border-subtle)] py-1.5 pr-2 font-medium">quant</th>
                <th scope="col" className="border-b border-[var(--border-subtle)] py-1.5 pr-2 text-right font-medium">layers</th>
                <th scope="col" className="border-b border-[var(--border-subtle)] py-1.5 pr-2 text-right font-medium">size</th>
                <th scope="col" className="border-b border-[var(--border-subtle)] py-1.5 pr-2 font-medium">state</th>
                <th scope="col" className="border-b border-[var(--border-subtle)] py-1.5 font-medium"><span className="sr-only">actions</span></th>
              </tr>
            </thead>
            <tbody>
              {models.map((model) => {
                const isCurrent = telemetry.data?.state.loaded === true && model.id === current
                const open = expanded === model.id
                return (
                  <Fragment key={model.id}>
                    <tr className="hover:bg-[var(--bg-hover)]">
                      <td className="max-w-[240px] min-w-[160px] truncate py-1.5 pr-3" title={model.path}>
                        {model.id}
                      </td>
                      <td className="py-1.5 pr-3 whitespace-nowrap text-[var(--text-secondary)]">
                        {model.model_type || '—'}
                        <span className="ml-1 text-[10px] text-[var(--text-tertiary)]">
                          {model.chat_template}
                        </span>
                      </td>
                      <td className="py-1.5 pr-3 whitespace-nowrap text-[var(--text-secondary)]">{model.quant}</td>
                      <td className="tnum py-1.5 pr-3 text-right whitespace-nowrap text-[var(--text-secondary)]">
                        {fmtInt(model.num_layers)}
                      </td>
                      <td className="tnum py-1.5 pr-3 text-right whitespace-nowrap text-[var(--text-secondary)]">
                        {fmtBytes(model.size_bytes)}
                      </td>
                      <td className="py-1.5 pr-3">
                        {isCurrent ? (
                          <Badge tone="exact">loaded</Badge>
                        ) : model.loaded ? (
                          <Badge tone="approx">stale</Badge>
                        ) : (
                          <Badge>idle</Badge>
                        )}
                      </td>
                      <td className="py-1.5">
                        {isCurrent ? (
                          <Button
                            variant="danger"
                            disabled={busyModel.length > 0 || swapping}
                            aria-label={`Unload ${model.id}`}
                            onClick={() => void unloadModel()}
                            icon={<Power size={11} strokeWidth={1.5} />}
                          >
                            Unload
                          </Button>
                        ) : (
                          <Button
                            variant="secondary"
                            disabled={busyModel.length > 0 || swapping || !model.config_ok}
                            aria-label={`${open ? 'Hide' : 'Show'} load options for ${model.id}`}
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
                            {busyModel === model.path ? 'Loading…' : 'Load'}
                          </Button>
                        )}
                      </td>
                    </tr>
                    {open ? (
                      <tr>
                        <td colSpan={7} className="bg-[var(--bg-canvas)] p-0">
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
