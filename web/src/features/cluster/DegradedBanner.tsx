import { AlertTriangle } from 'lucide-react'
import { useState } from 'react'

import type { ClusterInfo } from '../../api/types'
import { Badge, Button } from '../../components/controls'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { clusterStore, connectCluster, disconnectCluster } from '../../stores/cluster'
import { fmtNum } from '../../lib/format'

/**
 * `degraded_local`: the tail died, the head kept the HTTP stream alive and now finishes
 * the turn on its own stage. Every number here is the recovery block of the cluster JSON.
 */
export function DegradedBanner({ cluster }: { cluster: ClusterInfo }) {
  const lastPair = useStore(clusterStore).lastPair
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)
  const peer = cluster.peer_node

  const reconnect = async (): Promise<void> => {
    if (!lastPair) return
    setBusy(true)
    await connectCluster(lastPair)
    setBusy(false)
  }

  const drop = async (): Promise<void> => {
    setBusy(true)
    await disconnectCluster()
    setBusy(false)
  }

  return (
    <div className="min-w-0 rounded-[var(--radius-md)] bg-[var(--amber-wash)] p-3 sm:p-4">
      <div className="flex min-w-0 flex-wrap items-start justify-between gap-2">
        <div className="flex min-w-0 flex-1 items-start gap-2">
          <AlertTriangle size={14} strokeWidth={1.5} className="mt-[2px] flex-none text-[var(--approx)]" />
          <div className="min-w-0">
            <div className="flex min-w-0 flex-wrap items-center gap-2">
              <Badge tone="approx">
                {t('Degraded Local · Epoch {n}', { n: cluster.session_epoch })}
              </Badge>
              <span className="text-[12px] text-[var(--text-primary)]">
                {t('The tail stage stopped; this node is completing the turn locally.')}
              </span>
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-[var(--text-secondary)]">
              {t('The open SSE stream was not broken — the head replayed its committed transcript after bumping session_epoch.')}
            </p>
          </div>
        </div>
        <div className="flex flex-none flex-wrap items-center gap-2">
          <Button
            variant="primary"
            disabled={busy || !lastPair}
            onClick={() => void reconnect()}
            title={lastPair ? t('Replay the saved pairing') : t('No saved pairing with a psk')}
          >
            {t('Reconnect')}
          </Button>
          <Button variant="danger" disabled={busy} onClick={() => void drop()}>
            {t('Disconnect / Unload')}
          </Button>
        </div>
      </div>

      <div className="tnum mt-2.5 grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] text-[var(--text-secondary)] md:grid-cols-4">
        <span className="min-w-0 truncate">
          <span className="text-[var(--text-tertiary)]">{t('last_fault')} </span>
          {cluster.recovery.last_fault || t('none')}
        </span>
        <span className="min-w-0 truncate">
          <span className="text-[var(--text-tertiary)]">{t('recovery_ms')} </span>
          {fmtNum(cluster.recovery.recovery_ms, 1)}
        </span>
        <span className="min-w-0 truncate">
          <span className="text-[var(--text-tertiary)]">{t('replayed_tokens')} </span>
          {cluster.recovery.replayed_tokens}
        </span>
        <span className="min-w-0 truncate">
          <span className="text-[var(--text-tertiary)]">{t('peer')} </span>
          {peer ? `${peer.host}:${peer.port}` : t('gone')}
        </span>
      </div>
    </div>
  )
}
