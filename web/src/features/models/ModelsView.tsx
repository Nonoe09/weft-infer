import { HardDrive, RefreshCw } from 'lucide-react'

import { Button, Card } from '../../components/controls'
import { ErrorBanner, Skeleton } from '../../components/feedback'
import { useStore } from '../../stores/createStore'
import { catalogStore, refreshAll } from '../../stores/catalog'
import { telemetryStore } from '../../stores/telemetry'
import { fmtBytes, fmtNum } from '../../lib/format'
import { AdvisorPanel } from './AdvisorPanel'
import { LocalModels } from './LocalModels'
import { Recommended } from './Recommended'

export function ModelsView() {
  const { report, hardwareError, loading } = useStore(catalogStore)
  const telemetry = useStore(telemetryStore)
  const hardware = report?.hardware

  return (
    <div className="scroll-y h-full p-3 sm:p-4">
      <div className="mb-3 flex items-center justify-between gap-2">
        <h2 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[var(--text-tertiary)]">
          Hardware profile
        </h2>
        <Button
          variant="secondary"
          onClick={() => void refreshAll()}
          icon={<RefreshCw size={12} strokeWidth={1.5} />}
        >
          Refresh
        </Button>
      </div>

      {hardwareError ? <ErrorBanner message={hardwareError} /> : null}

      <Recommended />

      <div className="mb-5 grid grid-cols-2 gap-2 lg:grid-cols-4">
        {loading && !hardware ? (
          <>
            <Skeleton className="h-[86px]" />
            <Skeleton className="h-[86px]" />
            <Skeleton className="h-[86px]" />
            <Skeleton className="h-[86px]" />
          </>
        ) : (
          <>
            <Card className="flex min-h-[86px] flex-col justify-between p-3">
              <p className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">Device</p>
              <p className="mt-1 truncate text-[13px]" title={hardware?.device || telemetry.data?.device.name}>
                {hardware?.device || telemetry.data?.device.name || 'unknown'}
              </p>
              <p className="text-[10px] text-[var(--text-tertiary)]">
                {hardware?.backend || telemetry.data?.backend || '—'}
                {hardware?.unified_memory ? ' · unified' : ''}
              </p>
            </Card>
            <Card className="flex min-h-[86px] flex-col justify-between p-3">
              <p className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">
                Usable memory
              </p>
              <p className="tnum mt-1 text-[15px] leading-none text-[var(--text-primary)]">
                {hardware ? fmtBytes(hardware.budget_bytes) : fmtBytes(telemetry.data?.memory?.usable_ram_bytes ?? 0)}
              </p>
              <p className="text-[10px] text-[var(--text-tertiary)]">
                nvme hot KV {hardware?.nvme_hot_kv ? 'on' : 'off'}
              </p>
            </Card>
            <Card className="flex min-h-[86px] flex-col justify-between p-3">
              <p className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">
                Device bandwidth
              </p>
              <p className="tnum mt-1 text-[15px] leading-none text-[var(--text-primary)]">
                {fmtNum(hardware?.device_bw_gbps ?? telemetry.data?.device.bw_gbps ?? 0)} GB/s
              </p>
              <p className="text-[10px] text-[var(--text-tertiary)]">
                CPU {fmtNum(hardware?.cpu_bw_gbps ?? 0)} GB/s
              </p>
            </Card>
            <Card className="flex min-h-[86px] flex-col justify-between p-3">
              <p className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">
                Host link
              </p>
              <p className="tnum mt-1 text-[15px] leading-none text-[var(--text-primary)]">
                {fmtNum(hardware?.pcie_gbps ?? 0)} GB/s
              </p>
              <p className="text-[10px] text-[var(--text-tertiary)]">PCIe measured</p>
            </Card>
          </>
        )}
      </div>

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1fr)_360px]">
        <LocalModels />
        <AdvisorPanel />
      </div>

      <p className="mt-4 flex items-center gap-1.5 text-[10px] text-[var(--text-tertiary)]">
        <HardDrive size={11} strokeWidth={1.5} />
        Table rows come from /v1/models/local (config.json + on-disk size). No estimates.
      </p>
    </div>
  )
}
