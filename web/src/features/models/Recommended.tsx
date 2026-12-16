// Hardware recommendation panel: scene cards backed by measured calibration, plus the
// ranked catalog. Remote targets download through the engine's authenticated API; the
// local-machine target keeps the desktop picker and native downloader.
import { useCallback, useEffect, useState } from 'react'

import { api } from '../../api/client'
import type { CatalogAdvice, CatalogView } from '../../api/desktop'
import { desktop } from '../../api/desktop'
import { Button } from '../../components/controls'
import { useI18n } from '../../i18n'
import { fmtBytes } from '../../lib/format'
import { catalogStore, loadModel, refreshAll } from '../../stores/catalog'
import { useStore } from '../../stores/createStore'
import { caps, desktopStore } from '../../stores/desktop'
import { isLocalProfile, localEngineStore, refreshLocalEngine } from '../../stores/localEngine'
import { ui } from '../../stores/ui'
import { copyText, loadBrowserCatalog, mirrorHostOf, mirrorWire, nextMirror, readMirrorPref, writeMirrorPref } from './browserCatalog'
import { CatalogList } from './CatalogList'
import { SceneCards } from './SceneCards'
import { mirrorDisplayName, useCatalogDownloads } from './useCatalogDownloads'

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function Recommended() {
  const { profiles, activeProfileId } = useStore(desktopStore)
  const { status } = useStore(localEngineStore)
  const [scope, setScope] = useState<'active_profile' | 'local_machine'>('active_profile')
  const [view, setView] = useState<CatalogView | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')
  const { t } = useI18n()
  const active = profiles.find((p) => p.id === activeProfileId) ?? profiles.find((p) => p.is_active) ?? null
  const local = caps.isDesktop && isLocalProfile(active) && status?.sidecar_available === true
  const effective = local ? 'local_machine' : scope

  useEffect(() => { if (caps.isDesktop && !status) void refreshLocalEngine() }, [status])

  const load = useCallback(async () => {
    try {
      setView(caps.isDesktop ? await desktop.models.catalog(effective) : await loadBrowserCatalog(readMirrorPref()))
      setError('')
    } catch (err) {
      setError(describe(err))
    }
  }, [effective])

  useEffect(() => { if (!caps.isDesktop && scope !== 'active_profile') setScope('active_profile') }, [scope])
  useEffect(() => { void load() }, [load])

  const { jobs, cancelJob, trackRemoteTask } = useCatalogDownloads(effective, view, () => void load())

  const apply = async (advice: CatalogAdvice | null): Promise<void> => {
    if (!advice) return
    setBusy(advice.id)
    try {
      let match = catalogStore.get().models.find((model) => model.path.endsWith(advice.filename))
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
      if (effective === 'active_profile') {
        const task = await api.startRemoteDownload({
          repo_id: advice.hf_repo,
          filename: advice.filename,
          ...(advice.mmproj_filename ? { mmproj_filename: advice.mmproj_filename } : {}),
          mirror: mirrorWire(view?.mirror ?? readMirrorPref()),
          model_id: advice.id,
        })
        trackRemoteTask(task)
      } else if (caps.isDesktop) {
        await desktop.models.download(advice.id)
      }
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
        ui.toast(t('Catalog offline; built-in catalog kept'), 'info', { duration: 3000 })
      }
    } catch {
      ui.toast(t('Catalog offline; built-in catalog kept'), 'info', { duration: 3000 })
    }
  }

  const toggleMirror = async (): Promise<void> => {
    const next = nextMirror(view?.mirror ?? readMirrorPref())
    setView((current) => (current ? { ...current, mirror: next } : current))
    if (caps.isDesktop) {
      await desktop.models.saveSettings(null, next)
      void load()
    } else {
      writeMirrorPref(next)
    }
  }

  const folder = async (): Promise<void> => {
    try {
      const dir = await desktop.models.pickDir()
      if (!dir) return
      await desktop.models.setLocalDir(dir)
      await Promise.all([refreshAll(), load()])
    } catch (err) {
      setError(describe(err))
    }
  }

  const copyDir = async (): Promise<void> => {
    const text = view?.models_dir ?? ''
    if (await copyText(text)) ui.toast(t('Copied'), 'info', { duration: 2000 })
    else setError(text)
  }

  const hardware = view?.hardware
  const mirror = view?.mirror ?? 'mirror'
  const mirrorName = t('Mirror: {name}', { name: mirrorDisplayName(mirror, t) })
  const mirrorHost = mirrorHostOf(mirror)
  return (
    <div className="loom-surface min-w-0 p-3 sm:p-4" data-testid="recommended-panel">
      <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
        <span className="text-[12px] font-medium text-[var(--text-primary)]">{t('Scene Picks')}</span>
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
        {caps.isDesktop ? (
          local ? null : (['active_profile', 'local_machine'] as const).map((value) => (
            <Button key={value} variant={effective === value ? 'secondary' : 'ghost'} onClick={() => setScope(value)}>
              {value === 'active_profile' ? t('Current server') : t('This machine')}
            </Button>
          ))
        ) : (
          <Button variant="secondary">{t('Current server')}</Button>
        )}
        <span className="min-w-0 flex-1" />
        {caps.isDesktop ? (
          <Button variant="ghost" onClick={() => void updateCatalog()}>{t('Update catalog')}</Button>
        ) : null}
        <Button variant="ghost" title={`${t('Download host')}: ${mirrorHost}`} onClick={() => void toggleMirror()}>
          {mirrorName}
        </Button>
      </div>

      {caps.isDesktop || effective === 'active_profile' ? (
        <div
          data-testid={effective === 'active_profile' ? 'remote-models-dir' : 'local-models-dir'}
          className="mt-1.5 flex min-w-0 items-center gap-1.5 rounded-[var(--radius-sm)] bg-[var(--bg-wash)] px-2 py-1 text-[10px] text-[var(--text-secondary)]"
        >
          <span className="min-w-0 flex-1 truncate" title={view?.models_dir}>
            {effective === 'active_profile' ? t('Server models dir') : t('models directory')}: {view?.models_dir || '—'}
            {effective === 'active_profile' && view?.disk_free_bytes
              ? ` · ${fmtBytes(view.disk_free_bytes)} ${t('free')}`
              : ''}
          </span>
          {caps.isDesktop && effective === 'local_machine' ? (
            <Button variant="ghost" title={view?.models_dir || t('models directory')} onClick={() => void folder()}>
              {t('Choose directory')}
            </Button>
          ) : null}
          <Button variant="ghost" onClick={() => void copyDir()}>
            {t('Copy path')}
          </Button>
        </div>
      ) : null}

      {error ? <p className="mt-1 text-[11px] text-[var(--error-text)]">{error}</p> : null}

      {view?.scenes?.length ? (
        <SceneCards
          scenes={view.scenes}
          jobs={jobs}
          busy={busy}
          onLoad={(model) => void apply(model)}
          onDownload={(model) => void download(model)}
          onCancel={(id) => void cancelJob(id)}
        />
      ) : null}

      {view ? (
        <CatalogList
          models={view.models}
          jobs={jobs}
          busy={busy}
          onApply={(model) => void apply(model)}
          onDownload={(model) => void download(model)}
          onCancel={(id) => void cancelJob(id)}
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
