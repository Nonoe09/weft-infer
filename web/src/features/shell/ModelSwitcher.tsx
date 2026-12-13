import { Search } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'

import { Badge, Button, TextInput } from '../../components/controls'
import { Modal } from '../../components/Modal'
import { useStore } from '../../stores/createStore'
import { catalogStore, loadModel, refreshCatalog } from '../../stores/catalog'
import { telemetryStore } from '../../stores/telemetry'
import { fmtBytes } from '../../lib/format'

export function ModelSwitcher({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { models, loading, busyModel } = useStore(catalogStore)
  const telemetry = useStore(telemetryStore)
  const [query, setQuery] = useState('')

  useEffect(() => {
    if (open) void refreshCatalog()
  }, [open])

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    if (needle.length === 0) return models
    return models.filter((model) => model.id.toLowerCase().includes(needle))
  }, [models, query])

  return (
    <Modal open={open} title="Load a local model" onClose={onClose} width={520}>
      <div className="mb-2 flex items-center gap-2">
        <Search size={13} strokeWidth={1.5} className="text-[var(--text-tertiary)]" />
        <TextInput
          autoFocus
          placeholder="Filter checkpoints under models-dir…"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
      </div>

      {loading && models.length === 0 ? (
        <p className="px-1 py-3 text-[12px] text-[var(--text-tertiary)]">Scanning models-dir…</p>
      ) : null}

      {!loading && filtered.length === 0 ? (
        <p className="px-1 py-3 text-[12px] text-[var(--text-secondary)]">
          No checkpoints found. Start the server with <code className="font-mono">--models-dir</code>{' '}
          pointing at a directory of HuggingFace model folders.
        </p>
      ) : null}

      <ul className="scroll-y -mx-1 max-h-[320px]">
        {filtered.map((model) => {
          const isCurrent = telemetry.data?.model === model.id && telemetry.data.state.loaded
          return (
            <li
              key={model.id}
              className="flex items-center gap-2 rounded-[var(--radius-sm)] px-1 py-1.5 hover:bg-[var(--bg-hover)]"
            >
              <div className="min-w-0 flex-1">
                <p className="truncate text-[12px]">{model.id}</p>
                <p className="truncate text-[10px] text-[var(--text-tertiary)]">
                  {model.model_type || 'unknown'} · {model.quant} · {model.chat_template} ·{' '}
                  {fmtBytes(model.size_bytes)}
                </p>
              </div>
              {isCurrent ? (
                <Badge tone="exact">loaded</Badge>
              ) : model.loaded ? (
                <Badge tone="approx">stale</Badge>
              ) : (
                <Button
                  variant="primary"
                  disabled={busyModel.length > 0}
                  onClick={() => {
                    void loadModel(model.path).then((ok) => {
                      if (ok) onClose()
                    })
                  }}
                >
                  {busyModel === model.path ? 'Loading…' : 'Load'}
                </Button>
              )}
            </li>
          )
        })}
      </ul>
    </Modal>
  )
}
