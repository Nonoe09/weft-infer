// Five task-scene recommendation cards (General / Reasoning / Vision / Coding / Long context).
import { BookOpen, Brain, Code2, Eye, Sparkles } from 'lucide-react'

import type { SceneAdvice } from '../../api/desktop'
import { Badge, Button } from '../../components/controls'
import { useI18n } from '../../i18n'
import type { MessageKey } from '../../i18n'
import { fmtBytes } from '../../lib/format'
import {
  downloadErrorText,
  hasSavedProgress,
  isActiveDownload,
  savedSize,
  type CatalogJob,
} from './useCatalogDownloads'

const SCENES: Record<string, { label: MessageKey; en: string; icon: typeof Sparkles }> = {
  general: { label: 'Scene general', en: 'General', icon: Sparkles },
  reasoning: { label: 'Scene reasoning', en: 'Reasoning', icon: Brain },
  vision: { label: 'Scene vision', en: 'Vision', icon: Eye },
  coding: { label: 'Scene coding', en: 'Coding', icon: Code2 },
  long_context: { label: 'Scene long context', en: 'Long context', icon: BookOpen },
}

function splitQuant(name: string, fallback: string): { base: string; quant: string } {
  const match = name.match(/^(.*?)\s*\(([^)]+)\)\s*$/)
  if (match) return { base: match[1], quant: match[2] }
  return { base: name, quant: fallback }
}

export function SceneCards({
  scenes,
  jobs,
  busy,
  onLoad,
  onDownload,
  onCancel,
}: {
  scenes: SceneAdvice[]
  jobs: Record<string, CatalogJob>
  busy: string
  onLoad: (advice: SceneAdvice['model']) => void
  onDownload: (advice: SceneAdvice['model']) => void
  onCancel: (id: string) => void
}) {
  const { t, locale } = useI18n()
  if (scenes.length === 0) return null
  return (
    <div className="loom-picks-grid mt-2.5" data-testid="scene-cards">
      {scenes.map((scene) => {
        const meta = SCENES[scene.scene] ?? { label: 'Scene general', en: 'General', icon: Sparkles }
        const Icon = meta.icon
        const model = scene.model
        const { base, quant } = model
          ? splitQuant(model.name, model.quant)
          : { base: '', quant: '' }
        const job = model ? jobs[model.id] : undefined
        const errorText = downloadErrorText(job, t)
        const active = isActiveDownload(job)
        const resumable = hasSavedProgress(job)
        const pct = job && job.total_bytes > 0 ? Math.round((job.done_bytes / job.total_bytes) * 100) : 0
        return (
          <div
            key={scene.scene}
            data-testid={`scene-card-${scene.scene}`}
            className="flex min-w-0 flex-col gap-1.5 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2.5"
          >
            <div className="flex min-w-0 items-center gap-1.5 text-[11px] font-medium text-[var(--text-primary)]">
              <Icon size={12} strokeWidth={1.6} className="flex-none text-[var(--text-tertiary)]" />
              <span className="truncate">{locale === 'zh-CN' ? t(meta.label) : meta.en}</span>
              {model ? (
                <Badge
                  tone={model.calibrated ? 'exact' : 'approx'}
                  className="ml-auto whitespace-nowrap"
                >
                  {model.calibrated ? t('Measured') : t('Estimated')}
                </Badge>
              ) : null}
            </div>
            {!model ? (
              <p className="text-[11px] text-[var(--text-tertiary)]">
                {t('No model fits this scene on this hardware.')}
              </p>
            ) : (
              <>
                <div className="flex min-w-0 items-center gap-1.5">
                  <p className="min-w-0 flex-1 truncate text-[12px] font-medium text-[var(--text-primary)]" title={model.name}>
                    {base}
                  </p>
                  {quant ? (
                    <Badge tone="neutral" className="flex-none whitespace-nowrap px-1.5 py-0 text-[9px]">
                      {quant}
                    </Badge>
                  ) : null}
                </div>
                <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 text-[10px] text-[var(--text-secondary)]">
                  <span className="tnum">{model.tok_per_s.toFixed(1)} tok/s</span>
                  <span className="tnum">{Math.round(model.recommended_ctx / 1024)}K ctx</span>
                  {model.pooled_kv_tokens && model.pooled_kv_tokens > model.recommended_ctx ? (
                    <span className="tnum">{Math.round(model.pooled_kv_tokens / 1024)}K pool</span>
                  ) : null}
                  <span className="tnum">{t('VRAM {n} GB', { n: model.memory_gb.toFixed(1) })}</span>
                  {model.kv_mode === 'tiered' ? (
                    <span className="text-[var(--approx)]">{t('tiered KV')}</span>
                  ) : null}
                </div>
                {errorText ? (
                  <p className="line-clamp-2 break-words text-[10px] text-[var(--error-text)]">{errorText}</p>
                ) : null}
                {model.downloaded ? (
                  <Button
                    variant="secondary"
                    className="mt-auto w-full"
                    disabled={busy === model.id}
                    onClick={() => onLoad(model)}
                  >
                    {busy === model.id ? t('Loading…') : t('Load recommended')}
                  </Button>
                ) : active && job ? (
                  <div className="mt-auto flex min-w-0 flex-col gap-1">
                    <div className="flex items-center justify-between gap-2 text-[10px] text-[var(--text-tertiary)]">
                      <span className="tnum">
                        {pct}% · {savedSize(job.done_bytes)}
                      </span>
                      <span className="tnum">{fmtBytes(job.speed_bps)}/s</span>
                    </div>
                    <div className="h-1 overflow-hidden rounded-full bg-[var(--bg-wash)]">
                      <div className="h-full bg-[var(--accent)]" style={{ width: `${pct}%` }} />
                    </div>
                    <Button variant="ghost" className="w-full" onClick={() => onCancel(model.id)}>
                      {t('Cancel')}
                    </Button>
                  </div>
                ) : resumable && job ? (
                  <div className="mt-auto flex min-w-0 flex-wrap items-center gap-1">
                    <Button
                      variant="secondary"
                      className="min-w-0 flex-1"
                      disabled={busy === model.id}
                      onClick={() => onDownload(model)}
                    >
                      {t('Resume download ({size})', { size: savedSize(job.done_bytes) })}
                    </Button>
                    <Button
                      variant="ghost"
                      className="flex-none px-1.5"
                      disabled={busy === model.id}
                      title={t('Clear partial')}
                      onClick={() => onCancel(model.id)}
                    >
                      {t('Clear partial')}
                    </Button>
                  </div>
                ) : (
                  <Button
                    variant="ghost"
                    className="mt-auto w-full"
                    disabled={busy === model.id}
                    onClick={() => onDownload(model)}
                  >
                    {model.needs_mmproj ? t('Download (with mmproj)') : t('Download')}
                  </Button>
                )}
              </>
            )}
          </div>
        )
      })}
    </div>
  )
}
