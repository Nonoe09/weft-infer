import { Gauge, Layers, Sparkles } from 'lucide-react'
import { useMemo, useState } from 'react'

import type { AdvisorPick } from '../../api/types'
import { Badge, Button, Card, SectionTitle, Select } from '../../components/controls'
import { CopyButton } from '../../components/CodeBlock'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { catalogStore, loadModel } from '../../stores/catalog'
import { fmtBytes, fmtInt, fmtNum } from '../../lib/format'

const PICK_LABELS = {
  fastest: { key: 'Fastest', icon: Gauge },
  most_capable: { key: 'Strongest', icon: Sparkles },
  longest_context: { key: 'Longest context', icon: Layers },
} as const

const MODE_KEYS = {
  FullResident: 'FullResident',
  TieredLongContext: 'TieredLongContext',
  HybridOffload: 'HybridOffload',
  HeteroMoE: 'HeteroMoE',
  NeedsCluster: 'NeedsCluster',
  Unsupported: 'Unsupported',
} as const

function PickCard({
  kind,
  pick,
  localPath,
}: {
  kind: keyof typeof PICK_LABELS
  pick: AdvisorPick
  localPath?: string
}) {
  const { t } = useI18n()
  const meta = PICK_LABELS[kind]
  const Icon = meta.icon
  const modeKey = MODE_KEYS[pick.mode as keyof typeof MODE_KEYS]
  return (
    <Card className="flex h-full min-w-0 flex-col gap-2 p-3">
      <div className="flex items-center gap-1.5 text-[11px] text-[var(--text-tertiary)]">
        <Icon size={12} strokeWidth={1.6} className="flex-none" />
        {t(meta.key)}
      </div>
      <p className="truncate text-[12px] font-medium text-[var(--text-primary)]" title={pick.id}>
        {pick.id}
      </p>
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[10px] text-[var(--text-secondary)]">
        <span className="tnum whitespace-nowrap">{fmtNum(pick.decode_tok_s)} tok/s</span>
        <span className="tnum whitespace-nowrap">{fmtInt(pick.safe_context)} ctx</span>
        <Badge tone="neutral">{modeKey ? t(modeKey) : pick.mode}</Badge>
      </div>
      {localPath ? (
        <Button variant="primary" className="mt-auto w-full" onClick={() => void loadModel(localPath)}>
          {t('Load now')}
        </Button>
      ) : (
        <div className="loom-cmd mt-auto">
          <code title={pick.launch}>{pick.launch}</code>
          <CopyButton text={pick.launch} />
        </div>
      )}
    </Card>
  )
}

export function AdvisorPanel() {
  const { report, models, hardwareError, offline } = useStore(catalogStore)
  const { t } = useI18n()
  const [family, setFamily] = useState('all')

  const families = useMemo(() => {
    const set = new Set<string>()
    for (const model of report?.models ?? []) {
      const id = model.id.toLowerCase()
      const key = id.includes('qwen')
        ? 'qwen'
        : id.includes('llama')
          ? 'llama'
          : id.includes('mistral') || id.includes('mixtral')
            ? 'mistral'
            : id.includes('deepseek')
              ? 'deepseek'
              : 'other'
      set.add(key)
    }
    return ['all', ...Array.from(set).sort()]
  }, [report])

  const rows = useMemo(() => {
    const all = report?.models ?? []
    if (family === 'all') return all
    return all.filter((model) => model.id.toLowerCase().includes(family))
  }, [report, family])

  const localPathFor = (id: string): string | undefined => {
    const needle = id.toLowerCase()
    const match = models.find((model) => {
      const name = model.id.toLowerCase()
      return name === needle || needle.includes(name) || name.includes(needle.split('/').pop() ?? name)
    })
    return match?.path
  }

  if (!report || !report.picks) {
    return (
      <Card className="min-w-0 p-3 sm:p-4">
        <SectionTitle>{t('Advisor')}</SectionTitle>
        <p className="text-[12px] text-[var(--text-tertiary)]">
          {hardwareError || (offline ? t('Offline') : t('Waiting for /v1/system/recommend…'))}
        </p>
      </Card>
    )
  }

  return (
    <div className="flex min-w-0 flex-col gap-4">
      <div className="min-w-0">
        <SectionTitle>{t('Advisor picks')}</SectionTitle>
        <div className="loom-picks-grid">
          {(['fastest', 'most_capable', 'longest_context'] as const).map((kind) => (
            <PickCard
              key={kind}
              kind={kind}
              pick={report.picks[kind]}
              localPath={localPathFor(report.picks[kind].id)}
            />
          ))}
        </div>
      </div>

      <Card className="min-w-0 p-3 sm:p-4">
        <SectionTitle
          right={
            <Select
              value={family}
              onChange={(event) => setFamily(event.target.value)}
              className="w-auto min-w-[94px] max-w-[132px]"
              aria-label={t('Model family')}
            >
              {families.map((value) => (
                <option key={value} value={value}>
                  {value === 'all' ? t('all') : value}
                </option>
              ))}
            </Select>
          }
        >
          {t('Compatibility')} ({rows.length})
        </SectionTitle>
        <div className="loom-table-wrap scroll-y max-h-[320px]">
          <table className="loom-table text-[11px]">
            <thead className="sticky top-0 z-10 bg-[var(--bg-surface)]">
              <tr>
                <th scope="col">{t('model')}</th>
                <th scope="col">{t('mode')}</th>
                <th scope="col" className="text-right">{t('tok/s')}</th>
                <th scope="col" className="text-right">{t('ctx')}</th>
                <th scope="col" className="text-right">{t('resident')}</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((model) => {
                const modeKey = MODE_KEYS[model.mode as keyof typeof MODE_KEYS]
                return (
                  <tr key={model.id}>
                    <td className="loom-col-grow" title={model.repo}>
                      {model.id}
                    </td>
                    <td className="loom-col-nowrap">
                      <Badge tone={model.mode === 'NeedsCluster' || model.mode === 'Unsupported' ? 'approx' : 'neutral'}>
                        {modeKey ? t(modeKey) : model.mode}
                      </Badge>
                    </td>
                    <td className="loom-col-nowrap tnum text-right">{fmtNum(model.decode_tok_s)}</td>
                    <td className="loom-col-nowrap tnum text-right">{fmtInt(model.safe_context)}</td>
                    <td className="loom-col-nowrap tnum text-right text-[var(--text-secondary)]">
                      {fmtBytes(model.resident_bytes)}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  )
}
