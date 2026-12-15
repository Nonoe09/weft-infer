// Hardware recommendation panel: five task-scene cards backed by measured calibration,
// plus the ranked catalog with recommended-config one-click loading and downloads.

import { useCallback, useEffect, useState } from 'react'

import type { CatalogAdvice, CatalogView, DownloadProgress } from '../../api/desktop'
import { desktop } from '../../api/desktop'
import { listenHost } from '../../api/hostBridge'
import { Button } from '../../components/controls'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { catalogStore, loadModel, refreshAll } from '../../stores/catalog'
import { caps } from '../../stores/desktop'
import { ui } from '../../stores/ui'
import { CatalogList } from './CatalogList'
import { SceneCards } from './SceneCards'

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function Recommended() {
  const [scope, setScope] = useState<'active_profile' | 'local_machine'>('active_profile')
  const [view, setView] = useState<CatalogView | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')
  const [jobs, setJobs] = useState<Record<string, DownloadProgress>>({})
  const local = useStore(catalogStore).models
  const { t } = useI18n()

  const load = useCallback(async () => {
    if (!caps.isDesktop) return
    try {
      setView(await desktop.models.catalog(scope))
      setError('')
    } catch (err) {
      setError(describe(err))
    }
  }, [scope])

  useEffect(() => {
    void load()
  }, [load])

  useEffect(() => {
    if (!caps.isDesktop) return
    let off = (): void => undefined
    void listenHost<DownloadProgress>('download:progress', (progress) => {
      setJobs((prev) => ({ ...prev, [progress.id]: progress }))
      if (progress.status === 'done') void refreshAll()
    }).then((fn) => {
      off = fn
    })
    return () => off()
  }, [])

  if (!caps.isDesktop) return null

  const apply = async (advice: CatalogAdvice | null): Promise<void> => {
    if (!advice) return
    setBusy(advice.id)
    try {
      let match = local.find((model) => model.path.endsWith(advice.filename))
      if (!match) {
        await refreshAll()
        match = catalogStore.get().models.find((model) => model.path.endsWith(advice.filename))
      }
      if (!match) {
        setError(t('{name} is downloaded; press Refresh in Models to list it', { name: advice.filename }))
        return
      }
      const knobs: Record<string, number | string | boolean> = {
        max_seq_len: advice.recommended_ctx || advice.max_seq_len,
      }
      if (advice.kv_type) knobs.kv_type = advice.kv_type
      if (advice.gpu_layers && advice.gpu_layers > 0) knobs.gpu_layers = advice.gpu_layers
      if (advice.hot_experts && advice.hot_experts > 0) knobs.hot_experts = advice.hot_experts
      if (advice.tiered_kv || advice.kv_mode === 'tiered') {
        knobs.kv_tiered = true
        if (advice.tier0_blocks > 0) knobs.kv_tier0_blocks = advice.tier0_blocks
        if (advice.ram_kv_mb && advice.ram_kv_mb > 0) knobs.ram_kv_budget_mb = advice.ram_kv_mb
      }
      if (!(await loadModel(match.path, knobs))) setError(t('the engine refused the load; see telemetry'))
    } catch (err) {
      setError(describe(err))
    } finally {
      setBusy('')
    }
  }

  const download = async (advice: CatalogAdvice | null): Promise<void> => {
    if (!advice) return
    setBusy(advice.id)
    try {
      await desktop.models.download(advice.id)
    } catch (err) {
      setError(describe(err))
    } finally {
      setBusy('')
    }
  }

  const updateCatalog = async (): Promise<void> => {
    try {
      const result = await desktop.models.updateCatalog()
      if (result.updated) {
        ui.toast(t('Catalog updated ({n} models)', { n: result.models }), 'success')
        void load()
      } else {
        ui.toast(t('Update failed; using built-in catalog: {error}', { error: result.message }), 'info')
      }
    } catch (err) {
      ui.toast(t('Update failed; using built-in catalog: {error}', { error: describe(err) }), 'info')
    }
  }

  const hardware = view?.hardware
  return (
    <div className="loom-surface min-w-0 p-3 sm:p-4" data-testid="recommended-panel">
      <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
        <span className="text-[12px] font-medium text-[var(--text-primary)]">{t('Recommended')}</span>
        {hardware ? (
          <span className="min-w-0 flex-1 truncate text-[11px] text-[var(--text-secondary)]">
            {hardware.label} · {hardware.vram_gb.toFixed(1)} GB
            {hardware.nodes > 1 ? ` ×${hardware.nodes}` : ''}
            {hardware.unified ? ` ${t('unified')}` : ''}
            {hardware.calibrated && hardware.efficiency > 0
              ? ` · ${t('Measured')} ${(hardware.efficiency * 100).toFixed(0)}%`
              : ''}
          </span>
        ) : (
          <span className="flex-1" />
        )}
      </div>

      <div className="mt-2.5 flex min-w-0 flex-wrap items-center gap-1.5">
        {(['active_profile', 'local_machine'] as const).map((value) => (
          <Button
            key={value}
            variant={scope === value ? 'secondary' : 'ghost'}
            onClick={() => setScope(value)}
          >
            {value === 'active_profile' ? t('Current server') : t('This machine')}
          </Button>
        ))}
        <span className="min-w-0 flex-1" />
        <Button variant="ghost" onClick={() => void updateCatalog()}>
          {t('Update catalog')}
        </Button>
        <Button
          variant="ghost"
          title={`${t('Download host')}: ${view?.mirror === 'hf' ? 'huggingface.co' : 'hf-mirror.com'}`}
          onClick={async () => {
            const next = view?.mirror === 'hf' ? 'mirror' : 'hf'
            await desktop.models.saveSettings(null, next)
            void load()
          }}
        >
          {view?.mirror === 'hf' ? 'HF' : t('Mirror')}
        </Button>
        <Button
          variant="ghost"
          title={view?.models_dir || t('models directory')}
          onClick={async () => {
            const dir = await desktop.models.pickDir()
            if (dir) {
              await desktop.models.saveSettings(dir, null)
              void load()
            }
          }}
        >
          {t('Folder')}
        </Button>
      </div>

      {error ? <p className="mt-1 text-[11px] text-[var(--error-text)]">{error}</p> : null}

      {view?.scenes?.length ? (
        <SceneCards
          scenes={view.scenes}
          busy={busy}
          onLoad={(model) => void apply(model)}
          onDownload={(model) => void download(model)}
        />
      ) : null}

      {view ? (
        <CatalogList
          models={view.models}
          jobs={jobs}
          busy={busy}
          onApply={(model) => void apply(model)}
          onDownload={(model) => void download(model)}
        />
      ) : (
        <p className="mt-2 px-1 text-[11px] text-[var(--text-tertiary)]">{t('Reading the catalog…')}</p>
      )}

      <p className="mt-1 px-1 text-[10px] text-[var(--text-tertiary)]">
        {t('catalog')}: {view ? (view.source === 'built-in' ? t('built-in') : view.source) : '…'}
      </p>
    </div>
  )
}
