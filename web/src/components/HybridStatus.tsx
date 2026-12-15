import type { OffloadInfo } from '../api/types'
import { useI18n } from '../i18n'

/** Bilingual status strip shared by Models and the Monitor (EnginePulse) popover. */
export function HybridStatus({ offload, className }: { offload?: OffloadInfo; className?: string }) {
  const { t } = useI18n()
  if (!offload || !offload.active || offload.total_layers <= 0) return null
  const ram = Math.max(0, offload.total_layers - offload.gpu_layers)
  return (
    <p
      data-testid="hybrid-offload-active"
      className={
        className ??
        'rounded-[var(--radius-sm)] bg-[var(--accent-wash)] px-2.5 py-2 text-[11px] text-[var(--accent)]'
      }
    >
      {t('Hybrid offload: {gpu}/{total} layers on GPU · {ram} layers in RAM', {
        gpu: offload.gpu_layers,
        total: offload.total_layers,
        ram,
      })}
    </p>
  )
}
