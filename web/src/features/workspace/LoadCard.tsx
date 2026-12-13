import { Cpu, Snowflake } from 'lucide-react'

import { Button, Card } from '../../components/controls'
import { useStore } from '../../stores/createStore'
import { catalogStore, loadModel } from '../../stores/catalog'
import { fmtBytes } from '../../lib/format'

/** Inline guidance when the engine is idle: real local checkpoints, one click to load. */
export function LoadCard() {
  const { models, busyModel, error } = useStore(catalogStore)
  const candidates = models.slice(0, 3)

  return (
    <Card className="mx-auto mt-6 w-full max-w-[560px] p-4">
      <div className="mb-2 flex items-center gap-2">
        <Cpu size={15} strokeWidth={1.5} className="text-[var(--text-tertiary)]" />
        <h2 className="text-[13px] font-medium">No model is loaded</h2>
      </div>
      <p className="mb-3 text-[12px] leading-relaxed text-[var(--text-secondary)]">
        The engine is running but its arena is empty. Load one of the checkpoints found in{' '}
        <span className="font-mono text-[11px]">models-dir</span> to start generating.
      </p>
      {error ? <p className="mb-2 text-[11px] text-[var(--error-text)]">{error}</p> : null}
      {candidates.length === 0 ? (
        <p className="text-[12px] text-[var(--text-tertiary)]">
          No checkpoints discovered. Restart with <span className="font-mono">--models-dir</span>{' '}
          pointing at your model folders.
        </p>
      ) : (
        <ul className="flex flex-col gap-1.5">
          {candidates.map((model) => (
            <li
              key={model.id}
              className="flex items-center gap-2 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] px-2 py-1.5"
            >
              <div className="min-w-0 flex-1">
                <p className="truncate text-[12px]">{model.id}</p>
                <p className="truncate text-[10px] text-[var(--text-tertiary)]">
                  {model.model_type || 'unknown'} · {model.quant} · {fmtBytes(model.size_bytes)}
                </p>
              </div>
              <Button
                variant="primary"
                disabled={busyModel.length > 0}
                onClick={() => void loadModel(model.path)}
              >
                {busyModel === model.path ? 'Loading…' : 'Load'}
              </Button>
            </li>
          ))}
        </ul>
      )}
      <p className="mt-3 flex items-center gap-1.5 text-[10px] text-[var(--text-tertiary)]">
        <Snowflake size={11} strokeWidth={1.5} />
        Loading rewrites the KV arena; in-flight requests are aborted first.
      </p>
    </Card>
  )
}
