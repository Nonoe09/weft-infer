import { useI18n } from '../../i18n'
import { fmtNum } from '../../lib/format'

export interface StageRange {
  label: string
  begin: number
  end: number
  stepMs: number
  hasEmbed: boolean
  hasLmHead: boolean
  /** CSS colour token for the segment. */
  color: string
  alive: boolean
}

/**
 * Proportional `[layer_begin, layer_end) / total_layers` bar for the two stages, with the
 * embed / lm_head owners spelled out. Percentages come straight from the cluster JSON.
 */
export function LayerBar({ total, stages }: { total: number; stages: StageRange[] }) {
  const { t } = useI18n()
  const safeTotal = Math.max(1, total)
  const left = (value: number): number => Math.max(0, Math.min(100, (value / safeTotal) * 100))
  const span = (begin: number, end: number): number => Math.max(0, left(end) - left(begin))

  return (
    <div>
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] text-[var(--text-tertiary)]">{t('layer distribution')}</span>
        <span className="tnum text-[10px] text-[var(--text-tertiary)]">
          {t('{n} layers', { n: total })}
        </span>
      </div>

      <div className="relative mt-2 h-2.5 w-full overflow-hidden rounded-full bg-[var(--bg-wash)]" role="img" aria-label={t('layer distribution')}>
        {stages.map((stage) => (
          <span
            key={`bar-${stage.label}`}
            title={`${stage.label} · layers ${stage.begin}–${stage.end}`}
            style={{
              left: `${left(stage.begin)}%`,
              width: `${span(stage.begin, stage.end)}%`,
              background: stage.alive ? stage.color : 'var(--text-tertiary)',
            }}
            className="absolute top-0 h-full border-r border-[var(--bg-canvas)] last:border-r-0"
          />
        ))}
      </div>

      <div className="tnum mt-1 flex items-center justify-between text-[10px] text-[var(--text-tertiary)]">
        <span>L0</span>
        <span>L{total}</span>
      </div>

      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1">
        {stages.map((stage) => (
          <span key={`chip-${stage.label}`} className="flex items-center gap-1 text-[10px]">
            <span
              className="h-1.5 w-1.5 rounded-full"
              style={{ background: stage.alive ? stage.color : 'var(--text-tertiary)' }}
            />
            <span className="text-[var(--text-secondary)]">{stage.label}</span>
            <span className="font-mono text-[var(--text-tertiary)]">
              {stage.hasEmbed ? 'embed' : stage.hasLmHead ? 'lm_head' : '—'}
            </span>
          </span>
        ))}
      </div>

      <div className="mt-2 grid grid-cols-1 gap-1 sm:grid-cols-2">
        {stages.map((stage) => (
          <div key={`row-${stage.label}`} className="flex items-baseline justify-between gap-2">
            <span className="text-[11px] text-[var(--text-secondary)]">
              {stage.label}
              <span className="tnum ml-1 text-[var(--text-tertiary)]">
                L{stage.begin}–L{stage.end}
              </span>
            </span>
            <span className="tnum text-[10px] text-[var(--text-tertiary)]">
              {stage.stepMs > 0 ? `${fmtNum(stage.stepMs, 2)} ms/step` : t('no samples')}
            </span>
          </div>
        ))}
      </div>
    </div>
  )
}
