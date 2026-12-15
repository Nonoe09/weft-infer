import { Search } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'

import { Badge, Button, TextInput } from '../../components/controls'
import { Modal } from '../../components/Modal'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { weftConsole } from '../../api/hostBridge'
import { caps, desktopStore, updateActiveSession } from '../../stores/desktop'
import { catalogStore, loadModel, refreshCatalog } from '../../stores/catalog'
import { telemetryStore } from '../../stores/telemetry'
import { fmtBytes } from '../../lib/format'
import { isImeComposing } from '../../lib/ime'

export function ModelSwitcher({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { models, remote, loading, busyModel } = useStore(catalogStore)
  const { t } = useI18n()
  const { session } = useStore(desktopStore)
  const [manual, setManual] = useState('')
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

  // A plain /v1 endpoint lists model ids but cannot load or unload anything, and it has
  // no paths, quantisation or file sizes to show.
  if (!weftConsole()) {
    const needle = query.trim().toLowerCase()
    const ids = remote.filter((id) => id.toLowerCase().includes(needle))
    const use = (id: string): void => {
      const value = id.trim()
      if (value.length === 0) return
      if (caps.isDesktop) void updateActiveSession({ model: value })
      onClose()
    }
    return (
      <Modal open={open} title={t('Pick a model')} onClose={onClose} width={520}>
        <div className="mb-2 flex items-center gap-2">
          <Search size={13} strokeWidth={1.5} className="text-[var(--text-tertiary)]" />
          <TextInput
            autoFocus
            aria-label={t('Filter models')}
            placeholder={t('Filter model ids…')}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
        </div>
        {ids.length === 0 ? (
          <p className="px-1 py-2 text-[11px] text-[var(--text-tertiary)]">
            {loading ? t('Asking /v1/models…') : t('No model ids reported; type one below.')}
          </p>
        ) : (
          <ul className="scroll-y -mx-1 max-h-[260px]">
            {ids.map((id) => (
              <li key={id} className="flex items-center gap-2 px-1.5 py-1.5">
                <span className="min-w-0 flex-1 truncate font-mono text-[11px]">{id}</span>
                {session?.model === id ? (
                  <Badge tone="exact">{t('current')}</Badge>
                ) : (
                  <Button variant="primary" onClick={() => use(id)} aria-label={`Use ${id}`}>
                    {t('Use')}
                  </Button>
                )}
              </li>
            ))}
          </ul>
        )}
        <div className="mt-2 flex items-center gap-2 border-t border-[var(--border-subtle)] pt-2">
          <TextInput
            aria-label={t('Model id')}
            placeholder={t('or type a model id…')}
            value={manual}
            onChange={(event) => setManual(event.target.value)}
            onKeyDown={(event) => {
              if (isImeComposing(event)) return
              if (event.key === 'Enter') use(manual)
            }}
          />
          <Button variant="secondary" onClick={() => use(manual)} disabled={manual.trim().length === 0}>
            {t('Use id')}
          </Button>
        </div>
      </Modal>
    )
  }

  return (
    <Modal open={open} title={t('Load a local model')} onClose={onClose} width={520}>
      <div
        className="mb-2 flex items-center gap-2"
        onKeyDown={(event) => {
          if (isImeComposing(event)) return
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
          aria-label={t('Filter local checkpoints')}
          placeholder={t('Filter checkpoints under models-dir…')}
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
      </div>

      {loading && models.length === 0 ? (
        <p className="px-1 py-3 text-[12px] text-[var(--text-tertiary)]">{t('Scanning models-dir…')}</p>
      ) : null}

      {!loading && filtered.length === 0 ? (
        <p className="px-1 py-3 text-[12px] text-[var(--text-secondary)]">
          {t('No checkpoints found. Start the server with --models-dir pointing at a directory of HuggingFace model folders.')}
        </p>
      ) : null}

      <ul className="scroll-y -mx-1 max-h-[320px]" role="listbox" aria-label={t('Local checkpoints')}>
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
                  {model.model_type || t('unknown')} · {model.quant} · {model.chat_template} ·{' '}
                  {fmtBytes(model.size_bytes)}
                </p>
              </div>
              {isCurrent ? (
                <Badge tone="exact">{t('loaded')}</Badge>
              ) : model.loaded ? (
                <Badge tone="approx">{t('stale')}</Badge>
              ) : (
                <Button
                  variant="primary"
                  disabled={busyModel.length > 0}
                  aria-label={`Load ${model.id}`}
                  onKeyDown={(event) => event.stopPropagation()}
                  onClick={() => pick(index)}
                >
                  {busyModel === model.path ? t('Loading…') : t('Load')}
                </Button>
              )}
            </li>
          )
        })}
      </ul>
      <p className="mt-2 text-[10px] text-[var(--text-tertiary)]">
        {t('Use arrow keys to move, Enter to load, Esc to close.')}
      </p>
    </Modal>
  )
}
