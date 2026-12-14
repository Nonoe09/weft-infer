import { Link2, Loader2 } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'

import type { ClusterConnectRequest, ClusterInfo } from '../../api/types'
import { Badge, Button, Card, SectionTitle } from '../../components/controls'
import { useI18n } from '../../i18n'
import { catalogStore } from '../../stores/catalog'
import { clusterStore, connectCluster } from '../../stores/cluster'
import { useStore } from '../../stores/createStore'
import { telemetryStore } from '../../stores/telemetry'
import { ui } from '../../stores/ui'
import { PairingFields, type Draft } from './PairingFields'
import { CONNECT_STAGES, stageLabel } from './stages'
import { TailRecipe } from './TailRecipe'

function initialDraft(): Draft {
  const pair = clusterStore.get().lastPair
  if (!pair) {
    return {
      model: '',
      peerHost: '',
      peerPort: '47820',
      psk: '',
      splitMode: 'auto',
      splitLayers: '',
      policy: 'balanced',
      codec: 'auto',
      vramBudget: '',
    }
  }
  const manual = pair.split !== undefined && pair.split !== 'auto'
  return {
    model: pair.model_dir,
    peerHost: pair.peer_host,
    peerPort: String(pair.peer_port),
    psk: pair.psk,
    splitMode: manual ? 'manual' : 'auto',
    splitLayers: manual ? String(pair.split) : '',
    policy: pair.policy ?? 'balanced',
    codec: pair.wire_codec ?? 'auto',
    vramBudget: pair.vram_budget_mib ? String(pair.vram_budget_mib) : '',
  }
}

/** Builds the validated connect body, or throws a message for the toast. */
function buildRequest(draft: Draft): ClusterConnectRequest {
  const port = Number.parseInt(draft.peerPort, 10)
  if (draft.model.length === 0) throw new Error('Choose a local model first')
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error('peer_port must be 1..65535')
  }
  if (draft.peerHost.trim().length === 0) throw new Error('peer_host is required')
  if (draft.psk.length < 8) throw new Error('psk must be at least 8 bytes')
  const layers = Number.parseInt(draft.splitLayers, 10)
  if (draft.splitMode === 'manual' && (!Number.isInteger(layers) || layers < 1 || layers > 512)) {
    throw new Error('split must be a layer count between 1 and 512')
  }
  const request: ClusterConnectRequest = {
    model_dir: draft.model,
    peer_host: draft.peerHost.trim(),
    peer_port: port,
    psk: draft.psk,
    split: draft.splitMode === 'auto' ? 'auto' : String(layers),
    policy: draft.policy,
    wire_codec: draft.codec,
  }
  const budget = Number.parseInt(draft.vramBudget, 10)
  if (Number.isFinite(budget) && budget > 0) request.vram_budget_mib = budget
  return request
}

export function PairingForm({ cluster }: { cluster: ClusterInfo }) {
  const models = useStore(catalogStore).models
  const lastError = useStore(telemetryStore).data?.state.last_error ?? ''
  const { t } = useI18n()
  const [draft, setDraft] = useState<Draft>(initialDraft)
  const [visible, setVisible] = useState(false)
  const [busy, setBusy] = useState(false)
  const toasted = useRef(false)

  const set = <K extends keyof Draft>(key: K, value: Draft[K]): void =>
    setDraft((d) => ({ ...d, [key]: value }))

  useEffect(() => {
    if (draft.model.length > 0 || models.length === 0) return
    set('model', models[0]?.id ?? '')
  }, [models, draft.model])

  useEffect(() => {
    if (cluster.loading_stage !== 'failed') {
      toasted.current = false
      return
    }
    if (toasted.current) return
    toasted.current = true
    ui.toast(lastError || t('cluster connect failed'), 'error')
  }, [cluster.loading_stage, lastError, t])

  const connecting = cluster.state === 'loading'
  const tailCommand = useMemo(() => {
    const model = draft.model.length > 0 ? `models/${draft.model}` : 'models/<model>'
    const split = draft.splitMode === 'auto' ? 'auto' : draft.splitLayers || 'auto'
    return `weft pp --role tail \\
  --model ${model} \\
  --split ${split} \\
  --port ${draft.peerPort || '47820'} \\
  --psk '${draft.psk || '<psk>'}' \\
  --pp-allow-reconnect`
  }, [draft.model, draft.splitMode, draft.splitLayers, draft.peerPort, draft.psk])

  const connect = async (): Promise<void> => {
    let request: ClusterConnectRequest
    try {
      request = buildRequest(draft)
    } catch (err) {
      const message = err instanceof Error ? err.message : 'invalid pairing'
      ui.toast(t(message as 'Choose a local model first'), 'error')
      return
    }
    setBusy(true)
    await connectCluster(request)
    setBusy(false)
  }

  return (
    <div className="loom-cluster-cols">
      <Card className="min-w-0 p-3 sm:p-4">
        <SectionTitle right={<Badge>{t('single node')}</Badge>}>{t('Pair a tail stage')}</SectionTitle>
        <p className="mb-3 text-[12px] leading-relaxed text-[var(--text-secondary)]">
          {t(
            'This head is serving alone. Start the tail on the second machine with the command on the right, then connect: the head loads embed + layers on this node and drives the tail over the authenticated PP link.',
          )}
        </p>

        <PairingFields
          draft={draft}
          models={models}
          visible={visible}
          set={set}
          toggleVisible={() => setVisible((v) => !v)}
        />

        <div className="mt-3 flex min-w-0 flex-wrap items-center gap-2">
          <Button
            variant="primary"
            disabled={busy || connecting}
            onClick={() => void connect()}
            icon={
              connecting ? (
                <Loader2 size={12} strokeWidth={1.5} className="animate-spin" />
              ) : (
                <Link2 size={12} strokeWidth={1.5} />
              )
            }
          >
            {connecting
              ? t('Connecting · {stage}', { stage: t(stageLabel(cluster.loading_stage) as 'Draining') })
              : t('Connect cluster')}
          </Button>
          {lastError && cluster.loading_stage === 'failed' ? (
            <span className="min-w-0 text-[11px] break-words text-[var(--error-text)]">{lastError}</span>
          ) : null}
        </div>

        {connecting ? (
          <div className="mt-3 rounded-[var(--radius-md)] bg-[var(--bg-wash)] px-3 py-2.5">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              {CONNECT_STAGES.map((stage) => (
                <span
                  key={stage}
                  className={`text-[11px] ${
                    stage === cluster.loading_stage
                      ? 'text-[var(--text-primary)]'
                      : 'text-[var(--text-tertiary)]'
                  }`}
                >
                  {t(stageLabel(stage) as 'Draining')}
                </span>
              ))}
            </div>
            <p className="tnum mt-1 text-[10px] text-[var(--text-tertiary)]">
              {t('loading_stage {stage} · epoch {n}', {
                stage: cluster.loading_stage || '—',
                n: cluster.session_epoch,
              })}
            </p>
          </div>
        ) : null}
      </Card>

      <TailRecipe command={tailCommand} />
    </div>
  )
}
