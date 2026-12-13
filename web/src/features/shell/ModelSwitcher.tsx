import { Search } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'

import { Badge, Button, TextInput } from '../../components/controls'
import { Modal } from '../../components/Modal'
import { useStore } from '../../stores/createStore'
import { caps, updateActiveSession } from '../../stores/desktop'
import { catalogStore, loadModel, refreshCatalog } from '../../stores/catalog'
import { telemetryStore } from '../../stores/telemetry'
import { fmtBytes } from '../../lib/format'

export function ModelSwitcher({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { models, loading, busyModel } = useStore(catalogStore)
  const telemetry = useStore(telemetryStore)
  const [query, setQuery] = useState('')
  const [active, setActive] = useState(0)

  useEffect(() => {
    if (open) void refreshCatalog()
  }, [open])

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    if (needle.length === 0) return models
    return models.filter((model) => model.id.toLowerCase().includes(needle))
  }, [models, query])

  useEffect(() => {
    setActive(0)
  }, [query, open])

  const current = telemetry.data?.model
  const loaded = telemetry.data?.state.loaded === true
  const pick = (index: number): void => {
    const model = filtered[index]
    if (!model || model.loaded) return
    void loadModel(model.path).then((ok) => {
      if (ok) {
        // The agent pins the session model; a load that does not update it would keep the
        // old id (and its old context window) for every following request.
        if (caps.isDesktop) void updateActiveSession({ model: model.id })
        onClose()
      }
    })
  }

  return (
    <Modal open={open} title="Load a local model" onClose={onClose} width={520}>
      <div
        className="mb-2 flex items-center gap-2"
        onKeyDown={(event) => {
          if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
            event.preventDefault()
            if (filtered.length === 0) return
            const delta = event.key === 'ArrowDown' ? 1 : -1
            setActive((index) => (index + delta + filtered.length) % filtered.length)
          } else if (event.key === 'Enter') {
            event.preventDefault()
            pick(active)
          }
        }}
      >
        <Search size={13} strokeWidth={1.5} className="text-[var(--text-tertiary)]" />
        <TextInput
          autoFocus
          aria-label="Filter local checkpoints"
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

      <ul className="scroll-y -mx-1 max-h-[320px]" role="listbox" aria-label="Local checkpoints">
        {filtered.map((model, index) => {
          const isCurrent = current === model.id && loaded
          return (
            <li
              key={model.id}
              role="option"
              aria-selected={index === active}
              className={`flex items-center gap-2 rounded-[var(--radius-sm)] px-1.5 py-1.5 ${
                index === active ? 'bg-[var(--bg-hover)]' : ''
              }`}
              onMouseEnter={() => setActive(index)}
            >
              <div className="min-w-0 flex-1">
                <p className="truncate text-[12px]" title={model.path}>
                  {model.id}
                </p>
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
                  aria-label={`Load ${model.id}`}
                  onKeyDown={(event) => event.stopPropagation()}
                  onClick={() => pick(index)}
                >
                  {busyModel === model.path ? 'Loading…' : 'Load'}
                </Button>
              )}
            </li>
          )
        })}
      </ul>
      <p className="mt-2 text-[10px] text-[var(--text-tertiary)]">
        <span className="tnum">↑ ↓</span> to move · <span className="tnum">Enter</span> to load ·{' '}
        <span className="tnum">Esc</span> to close
      </p>
    </Modal>
  )
}
