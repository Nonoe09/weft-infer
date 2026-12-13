import { Gauge, Layers, Sparkles } from 'lucide-react'
import { useMemo, useState } from 'react'

import type { AdvisorPick } from '../../api/types'
import { Badge, Button, Card, SectionTitle, Select } from '../../components/controls'
import { CopyButton } from '../../components/CodeBlock'
import { useStore } from '../../stores/createStore'
import { catalogStore, loadModel } from '../../stores/catalog'
import { fmtBytes, fmtInt, fmtNum } from '../../lib/format'

const PICK_LABELS: Record<string, { label: string; icon: typeof Gauge }> = {
  fastest: { label: 'Fastest', icon: Gauge },
  most_capable: { label: 'Strongest', icon: Sparkles },
  longest_context: { label: 'Longest context', icon: Layers },
}

function PickCard({
  kind,
  pick,
  localPath,
}: {
  kind: string
  pick: AdvisorPick
  localPath?: string
}) {
  const meta = PICK_LABELS[kind] ?? { label: kind, icon: Gauge }
  const Icon = meta.icon
  return (
    <Card className="flex h-full flex-col gap-1.5 p-3">
      <div className="flex items-center gap-1.5 text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">
        <Icon size={12} strokeWidth={1.5} />
        {meta.label}
      </div>
      <p className="truncate text-[12px]" title={pick.id}>
        {pick.id}
      </p>
      <div className="flex items-center gap-2 text-[10px] text-[var(--text-secondary)]">
        <span className="tnum">{fmtNum(pick.decode_tok_s)} tok/s</span>
        <span className="tnum">{fmtInt(pick.safe_context)} ctx</span>
        <Badge tone="neutral">{pick.mode}</Badge>
      </div>
      {localPath ? (
        <Button variant="primary" className="mt-auto" onClick={() => void loadModel(localPath)}>
          Load now
        </Button>
      ) : (
        <div className="mt-auto flex items-center justify-between gap-2 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-1.5 py-1">
          <code className="truncate font-mono text-[10px] text-[var(--text-secondary)]" title={pick.launch}>
            {pick.launch}
          </code>
          <CopyButton text={pick.launch} label="cli" />
        </div>
      )}
    </Card>
  )
}

export function AdvisorPanel() {
  const { report, models, hardwareError } = useStore(catalogStore)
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
      <Card className="p-3">
        <SectionTitle>Advisor</SectionTitle>
        <p className="text-[12px] text-[var(--text-tertiary)]">
          {hardwareError || 'Waiting for /v1/system/recommend…'}
        </p>
      </Card>
    )
  }

  return (
    <div className="flex flex-col gap-4">
      <div>
        <SectionTitle>Advisor picks</SectionTitle>
        <div className="grid auto-rows-fr grid-cols-1 gap-2">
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

      <Card className="p-3">
        <SectionTitle
          right={
            <Select value={family} onChange={(event) => setFamily(event.target.value)} className="w-[110px]">
              {families.map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </Select>
          }
        >
          Compatibility ({rows.length})
        </SectionTitle>
        <div className="scroll-x max-h-[300px] overflow-y-auto">
          <table className="w-full min-w-[340px] border-collapse text-left text-[11px]">
            <thead className="sticky top-0 z-10 bg-[var(--bg-surface)]">
              <tr className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">
                <th scope="col" className="border-b border-[var(--border-subtle)] py-1 pr-2 font-medium">model</th>
                <th scope="col" className="border-b border-[var(--border-subtle)] py-1 pr-2 font-medium">mode</th>
                <th scope="col" className="border-b border-[var(--border-subtle)] py-1 pr-2 text-right font-medium">tok/s</th>
                <th scope="col" className="border-b border-[var(--border-subtle)] py-1 pr-2 text-right font-medium">ctx</th>
                <th scope="col" className="border-b border-[var(--border-subtle)] py-1 text-right font-medium">resident</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((model) => (
                <tr key={model.id} className="hover:bg-[var(--bg-hover)]">
                  <td className="max-w-[150px] truncate py-1 pr-2" title={model.repo}>
                    {model.id}
                  </td>
                  <td className="py-1 pr-2 whitespace-nowrap">
                    <Badge tone={model.mode === 'NeedsCluster' ? 'approx' : 'neutral'}>
                      {model.mode}
                    </Badge>
                  </td>
                  <td className="tnum py-1 pr-2 text-right">{fmtNum(model.decode_tok_s)}</td>
                  <td className="tnum py-1 pr-2 text-right">{fmtInt(model.safe_context)}</td>
                  <td className="tnum py-1 text-right text-[var(--text-secondary)]">
                    {fmtBytes(model.resident_bytes)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  )
}
