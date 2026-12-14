import { Cpu, Snowflake } from 'lucide-react'

import { Button, Card } from '../../components/controls'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { catalogStore, loadModel } from '../../stores/catalog'
import { fmtBytes } from '../../lib/format'

/** Inline guidance when the engine is idle: real local checkpoints, one click to load. */
export function LoadCard() {
  const { models, busyModel, error } = useStore(catalogStore)
  const { t } = useI18n()
  const candidates = models.slice(0, 3)

  return (
    <Card className="mx-auto mt-6 w-full max-w-[560px] p-4">
      <div className="mb-2 flex items-center gap-2">
        <Cpu size={15} strokeWidth={1.5} className="text-[var(--text-tertiary)]" />
        <h2 className="text-[13px] font-medium">{t('No model is loaded')}</h2>
      </div>
      <p className="mb-3 text-[12px] leading-relaxed text-[var(--text-secondary)]">
        {t('The engine is running but its arena is empty. Load one of the checkpoints found in models-dir to start generating.')}
      </p>
      {error ? <p className="mb-2 text-[11px] text-[var(--error-text)]">{error}</p> : null}
      {candidates.length === 0 ? (
        <p className="text-[12px] text-[var(--text-tertiary)]">
          {t('No checkpoints discovered. Restart with --models-dir pointing at your model folders.')}
        </p>
      ) : (
        <ul className="flex flex-col gap-1.5">
          {candidates.map((model) => (
            <li
              key={model.id}
              className="flex min-w-0 items-center gap-2 rounded-[var(--radius-md)] bg-[var(--bg-wash)] px-2.5 py-2"
            >
              <div className="min-w-0 flex-1">
                <p className="truncate text-[12px]" title={model.id}>
                  {model.id}
                </p>
                <p className="truncate text-[10px] text-[var(--text-tertiary)]">
                  {model.model_type || t('unknown')} · {model.quant} · {fmtBytes(model.size_bytes)}
                </p>
              </div>
              <Button
                variant="primary"
                disabled={busyModel.length > 0}
                onClick={() => void loadModel(model.path)}
              >
                {busyModel === model.path ? t('Loading…') : t('Load')}
              </Button>
            </li>
          ))}
        </ul>
      )}
      <p className="mt-3 flex items-center gap-1.5 text-[10px] text-[var(--text-tertiary)]">
        <Snowflake size={11} strokeWidth={1.5} />
        {t('Loading rewrites the KV arena; in-flight requests are aborted first.')}
      </p>
    </Card>
  )
}
