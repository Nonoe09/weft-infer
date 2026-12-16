import { HardDrive, RefreshCw } from 'lucide-react'

import { Button } from '../../components/controls'
import { ErrorBanner, Skeleton } from '../../components/feedback'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { catalogStore, refreshAll } from '../../stores/catalog'
import { telemetryStore } from '../../stores/telemetry'
import { fmtBytes, fmtNum } from '../../lib/format'
import { AdvisorPanel } from './AdvisorPanel'
import { LocalEngineCard } from './LocalEngineCard'
import { LocalModels } from './LocalModels'
import { Recommended } from './Recommended'

export function ModelsView() {
  const { report, hardwareError, loading, offline } = useStore(catalogStore)
  const telemetry = useStore(telemetryStore)
  const { t } = useI18n()
  const hardware = report?.hardware
  const deviceName = hardware?.device || telemetry.data?.device.name || t('unknown')
  const backend = hardware?.backend || telemetry.data?.backend || '—'
  const unified = hardware?.unified_memory ? ` · ${t('unified')}` : ''

  return (
    <div className="loom-page" data-view="models">
      <div className="loom-page-head">
        <div className="min-w-0">
          <h1 className="text-[15px] font-semibold tracking-[-0.01em] text-[var(--text-primary)]">
            {t('Hardware profile')}
          </h1>
          <p className="mt-0.5 truncate text-[11px] text-[var(--text-tertiary)]">
            {deviceName} · {backend}
          </p>
        </div>
        <Button
          variant="secondary"
          onClick={() => void refreshAll()}
          icon={<RefreshCw size={12} strokeWidth={1.5} />}
        >
          {t('Refresh')}
        </Button>
      </div>

      <LocalEngineCard />
      {hardwareError && !offline ? <ErrorBanner message={hardwareError} /> : null}

      <div className="loom-kpi-grid">
        {loading && !hardware ? (
          <>
            <Skeleton className="h-[88px]" />
            <Skeleton className="h-[88px]" />
            <Skeleton className="h-[88px]" />
            <Skeleton className="h-[88px]" />
          </>
        ) : (
          <>
            <div className="loom-kpi">
              <p className="loom-kpi-label">{t('Device')}</p>
              <p className="loom-kpi-value font-medium" title={deviceName}>
                {deviceName}
              </p>
              <p className="loom-kpi-sub">
                {backend}
                {unified}
              </p>
            </div>
            <div className="loom-kpi">
              <p className="loom-kpi-label">{t('Usable memory')}</p>
              <p className="loom-kpi-value tnum">
                {hardware ? fmtBytes(hardware.budget_bytes) : fmtBytes(telemetry.data?.memory?.usable_ram_bytes ?? 0)}
              </p>
              <p className="loom-kpi-sub">
                {t(hardware?.nvme_hot_kv ? 'NVMe hot KV on' : 'NVMe hot KV off')}
              </p>
            </div>
            <div className="loom-kpi">
              <p className="loom-kpi-label">{t('Device bandwidth')}</p>
              <p className="loom-kpi-value tnum">
                {fmtNum(hardware?.device_bw_gbps ?? telemetry.data?.device.bw_gbps ?? 0)} GB/s
              </p>
              <p className="loom-kpi-sub">CPU {fmtNum(hardware?.cpu_bw_gbps ?? 0)} GB/s</p>
            </div>
            <div className="loom-kpi">
              <p className="loom-kpi-label">{t('Host link')}</p>
              <p className="loom-kpi-value tnum">{fmtNum(hardware?.pcie_gbps ?? 0)} GB/s</p>
              <p className="loom-kpi-sub">{t('PCIe measured')}</p>
            </div>
          </>
        )}
      </div>

      <Recommended />

      <div className="loom-models-cols">
        <LocalModels />
        <AdvisorPanel />
      </div>

      <p className="loom-soft-note flex items-start gap-1.5">
        <HardDrive size={11} strokeWidth={1.5} className="mt-[2px] flex-none" />
        <span>{t('Table rows come from /v1/models/local (.gguf and HuggingFace config.json + on-disk size). No estimates.')}</span>
      </p>
    </div>
  )
}
