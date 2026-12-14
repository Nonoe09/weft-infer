// Hardware recommendation panel: the studio's own catalog, ranked for the active engine or
// this machine, with a one-click load and a resumable download behind each row.

import { useCallback, useEffect, useState } from 'react'

import type { CatalogAdvice, CatalogView, DownloadProgress, Fit } from '../../api/desktop'
import { desktop } from '../../api/desktop'
import { listenHost } from '../../api/hostBridge'
import { Badge, Button } from '../../components/controls'
import { useI18n } from '../../i18n'
import { fmtBytes } from '../../lib/format'
import { useStore } from '../../stores/createStore'
import { catalogStore, loadModel, refreshAll } from '../../stores/catalog'
import { caps } from '../../stores/desktop'

const FIT_TONE: Record<Fit, 'exact' | 'accent' | 'neutral'> = {
  recommended: 'exact',
  tiered_kv: 'accent',
  multi_node_pp: 'accent',
  insufficient: 'neutral',
}

const FIT_LABEL = {
  recommended: 'fits',
  tiered_kv: 'tiered KV',
  multi_node_pp: 'multi-node',
  insufficient: 'too big',
} as const

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}
export function Recommended() {
  const [scope, setScope] = useState<'active_profile' | 'local_machine'>('active_profile')
  const [view, setView] = useState<CatalogView | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')
  const [all, setAll] = useState(false)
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

  const apply = async (advice: CatalogAdvice): Promise<void> => {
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
      const knobs: Record<string, number | string | boolean> = { max_seq_len: advice.max_seq_len }
      if (advice.tiered_kv) {
        knobs.kv_tiered = true
        if (advice.tier0_blocks > 0) knobs.kv_tier0_blocks = advice.tier0_blocks
      }
      if (!(await loadModel(match.path, knobs))) setError(t('the engine refused the load; see telemetry'))
    } catch (err) {
      setError(describe(err))
    } finally {
      setBusy('')
    }
  }

  const download = async (advice: CatalogAdvice): Promise<void> => {
    setBusy(advice.id)
    try {
      await desktop.models.download(advice.id)
    } catch (err) {
      setError(describe(err))
    } finally {
      setBusy('')
    }
  }

  const rows = (view?.models ?? []).filter((model) => all || model.fit !== 'insufficient')
  const hardware = view?.hardware
  const tooBig = view?.models.filter((m) => m.fit === 'insufficient').length ?? 0

  return (
    <div className="loom-surface min-w-0 p-3 sm:p-4">
      <button
        type="button"
        onClick={() => setAll((value) => !value)}
        className="flex w-full min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-left"
        title={t('Toggle models this target cannot run')}
      >
        <span className="text-[12px] font-medium text-[var(--text-primary)]">{t('Recommended')}</span>
        {hardware ? (
          <span className="min-w-0 flex-1 truncate text-[11px] text-[var(--text-secondary)]">
            {hardware.label} · {hardware.vram_gb.toFixed(1)} GB
            {hardware.nodes > 1 ? ` ×${hardware.nodes}` : ''}
            {hardware.unified ? ` ${t('unified')}` : ''}
          </span>
        ) : (
          <span className="flex-1" />
        )}
        <span className="ml-auto shrink-0 text-[10px] text-[var(--text-tertiary)]">
          {all ? t('hide too-big') : t('{n} too big', { n: tooBig })}
        </span>
      </button>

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

      <div className="scroll-y mt-1 max-h-[280px]">
        {rows.slice(0, all ? 40 : 10).map((model) => {
          const job = jobs[model.id]
          const active = job && job.status !== 'done' && job.status !== 'canceled'
          const pct = job && job.total_bytes > 0 ? Math.round((job.done_bytes / job.total_bytes) * 100) : 0
          return (
            <div key={model.id} className="loom-catalog-row">
              <div className="loom-catalog-main">
                <p className="truncate text-[12px] font-medium text-[var(--text-primary)]" title={model.name}>
                  {model.name}
                </p>
                <p className="truncate text-[10px] text-[var(--text-tertiary)]" title={model.note}>
                  {model.params_b.toFixed(1)}B · {model.quant} · {model.size_gb.toFixed(1)} GB
                  {model.max_seq_len ? ` · ${Math.round(model.max_seq_len / 1024)}K ctx` : ''}
                  {model.note ? ` · ${model.note}` : ''}
                </p>
                {active && job ? (
                  <div className="mt-1.5 flex min-w-0 items-center gap-2">
                    <div className="h-1 min-w-0 flex-1 overflow-hidden rounded-full bg-[var(--bg-wash)]">
                      <div className="h-full bg-[var(--accent)]" style={{ width: `${pct}%` }} />
                    </div>
                    <span className="tnum flex-none text-[10px] text-[var(--text-tertiary)]">
                      {fmtBytes(job.done_bytes)} · {fmtBytes(job.speed_bps)}/s
                    </span>
                  </div>
                ) : null}
                {job?.status === 'error' && job.error ? (
                  <p className="truncate text-[10px] text-[var(--error-text)]">{job.error}</p>
                ) : null}
              </div>
              <div className="loom-catalog-actions">
                <Badge tone={FIT_TONE[model.fit]} className="whitespace-nowrap">
                  {t(FIT_LABEL[model.fit])}
                </Badge>
                {active && job ? (
                  <>
                    <Button
                      variant="ghost"
                      onClick={() =>
                        void (job.status === 'paused'
                          ? desktop.models.download(model.id)
                          : desktop.models.pauseDownload(model.id))
                      }
                    >
                      {job.status === 'paused' ? t('Resume') : t('Pause')}
                    </Button>
                    <Button variant="ghost" onClick={() => void desktop.models.cancelDownload(model.id)}>
                      {t('Cancel')}
                    </Button>
                  </>
                ) : model.downloaded ? (
                  <Button variant="secondary" disabled={busy === model.id} onClick={() => void apply(model)}>
                    {busy === model.id ? t('Loading…') : t('Load')}
                  </Button>
                ) : (
                  <Button
                    variant="ghost"
                    disabled={model.fit === 'insufficient' || busy === model.id}
                    onClick={() => void download(model)}
                  >
                    {t('Download')}
                  </Button>
                )}
              </div>
            </div>
          )
        })}
        {rows.length === 0 && !error ? (
          <p className="px-2 py-2 text-[11px] text-[var(--text-tertiary)]">
            {view ? t('No catalog entry fits this target.') : t('Reading the catalog…')}
          </p>
        ) : null}
      </div>
      <p className="mt-1 px-1 text-[10px] text-[var(--text-tertiary)]">
        {t('catalog')}: {view ? (view.source === 'built-in' ? t('built-in') : view.source) : '…'}
      </p>
    </div>
  )
}
