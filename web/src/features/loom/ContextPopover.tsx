// Context Inspector popover: billing-style token breakdown, segmented share bar,
// attachment truncation rows and safe manual compaction. Reuses FixedPopover for
// four-edge viewport clamping.
import type { RefObject } from 'react'

import type { ContextInspect } from '../../api/desktop'
import { FixedPopover } from '../../components/FixedPopover'
import { Button } from '../../components/controls'
import { useI18n } from '../../i18n'
import { fmtInt } from '../../lib/format'

function shortTokens(value: number): string {
  if (value >= 1000) return `${(value / 1000).toFixed(1)}K`
  return String(Math.max(0, Math.round(value)))
}

export function ContextPopover({
  open,
  anchor,
  onClose,
  data,
  error,
  compacting,
  onCompact,
}: {
  open: boolean
  anchor: RefObject<HTMLElement | null>
  onClose: () => void
  data: ContextInspect | null
  error: string
  compacting: boolean
  onCompact: () => void
}) {
  const { t } = useI18n()
  const limit = Math.max(1, data?.context_limit ?? 1)
  const total = data?.total_tokens ?? 0
  const free = Math.max(0, limit - total)
  const pctOf = (value: number): number => Math.max(0, Math.min(100, (value / limit) * 100))
  const cached = data?.cached_tokens ?? 0
  const cachedPct = total > 0 ? Math.min(100, Math.round((cached / total) * 100)) : 0
  const rows: Array<{ key: string; label: string; value: number; tone: string }> = data
    ? [
        { key: 'system', label: t('System & rules'), value: data.system_tokens, tone: 'sys' },
        { key: 'tools', label: t('Tool definitions'), value: data.tools_tokens, tone: 'tools' },
        {
          key: 'attachments',
          label: t('Attachment documents'),
          value: data.attachments_tokens,
          tone: 'att',
        },
        { key: 'history', label: t('Conversation history'), value: data.history_tokens, tone: 'hist' },
        { key: 'free', label: t('Free remaining'), value: free, tone: 'free' },
      ]
    : []

  return (
    <FixedPopover
      open={open}
      anchor={anchor}
      onClose={onClose}
      width={360}
      align="right"
      prefer="top"
      label={t('Context usage')}
      className="loom-ctx-pop"
    >
      {error ? (
        <div className="loom-popover-section text-[11px] text-[var(--error-text)]">{error}</div>
      ) : null}
      {!data ? (
        <div className="loom-popover-section text-[11px] text-[var(--text-tertiary)]">
          {t('Reading context…')}
        </div>
      ) : (
        <>
          <div className="loom-popover-section">
            <div className="flex items-center justify-between gap-2">
              <p className="flex min-w-0 items-center gap-1.5 text-[11px] font-medium text-[var(--text-primary)]">
                <span className="truncate">{t('Context usage')}</span>
                <span
                  data-testid="ctx-exact-badge"
                  className={`flex-none rounded-full px-1.5 py-0.5 text-[9px] font-medium ${
                    data.exact
                      ? 'bg-[var(--badge-exact-bg)] text-[var(--exact)]'
                      : 'bg-[var(--badge-approx-bg)] text-[var(--approx)]'
                  }`}
                >
                  {data.exact ? t('Exact') : t('Est.')}
                </span>
              </p>
              {cached > 0 ? (
                <span className="loom-ctx-cache">
                  {t('Prefix cache {n} tok ({pct}%)', { n: shortTokens(cached), pct: cachedPct })}
                </span>
              ) : null}
            </div>
            <p className="mt-1.5 font-mono text-[12px] tnum text-[var(--text-primary)]">
              {t('{used} / {limit} tokens ({pct}%)', { used: fmtInt(total), limit: fmtInt(limit), pct: data.used_pct.toFixed(1) })}
            </p>
            <div className="loom-ctx-bar" role="img" aria-label={t('Context share')}>
              {rows.map((row) => (
                <span
                  key={row.key}
                  className={`loom-ctx-seg ${row.tone}`}
                  style={{ width: `${pctOf(row.value)}%` }}
                  title={t('{label}: {n} tok', { label: row.label, n: fmtInt(row.value) })}
                />
              ))}
            </div>
          </div>

          <div className="loom-popover-section space-y-1.5">
            {rows.map((row) => (
              <div key={row.key} className="loom-kv">
                <span className="flex min-w-0 items-center gap-1.5">
                  <span className={`loom-ctx-dot ${row.tone}`} aria-hidden="true" />
                  <span className="truncate">{row.label}</span>
                </span>
                <b>
                  {fmtInt(row.value)}
                  <span className="ml-2 inline-block w-[42px] text-right text-[10px] text-[var(--text-tertiary)]">
                    {pctOf(row.value).toFixed(1)}%
                  </span>
                </b>
              </div>
            ))}
          </div>

          {data.attachments.length > 0 ? (
            <div className="loom-popover-section">
              <p className="mb-1.5 text-[10px] uppercase tracking-[0.1em] text-[var(--text-tertiary)]">
                {t('Active attachments')}
              </p>
              <div className="space-y-1.5">
                {data.attachments.map((item, index) => {
                  const kept =
                    item.kind === 'document' && item.total_chars > 0
                      ? Math.max(1, Math.round((item.included_chars / item.total_chars) * 100))
                      : 100
                  return (
                    <div
                      key={`${item.name}-${index}`}
                      className="flex min-w-0 items-center justify-between gap-2 text-[11px]"
                      title={`${item.name} · ${item.included_chars}/${item.total_chars} chars · ${fmtInt(item.tokens)} / ${fmtInt(item.total_tokens)} tokens`}
                    >
                      <span className="min-w-0 flex-1 truncate text-[var(--text-secondary)]">
                        {item.name}
                      </span>
                      <span className="tnum flex-none font-mono text-[10px] text-[var(--text-tertiary)]">
                        {shortTokens(item.tokens)} tok
                        {item.kind === 'document'
                          ? ` · ${t('kept {pct}%', { pct: kept })}`
                          : ''}
                      </span>
                    </div>
                  )
                })}
              </div>
            </div>
          ) : null}

          <div className="loom-popover-section flex items-center justify-between gap-2">
            <span className="min-w-0 text-[10px] leading-relaxed text-[var(--text-tertiary)]">
              {t('Auto-compact at {pct}% · {n}×', {
                pct: Math.round(data.auto_compact_threshold_pct),
                n: data.compacted_count,
              })}
            </span>
            <Button variant="secondary" disabled={compacting} onClick={onCompact}>
              {compacting ? t('Compacting…') : t('Compact now')}
            </Button>
          </div>
        </>
      )}
    </FixedPopover>
  )
}
