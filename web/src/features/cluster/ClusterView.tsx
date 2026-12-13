import { Network, RefreshCw } from 'lucide-react'
import { useEffect, useState } from 'react'

import { Badge, Button } from '../../components/controls'
import { ErrorBanner, Skeleton } from '../../components/feedback'
import { fmtRelative } from '../../lib/format'
import { clusterStore, refreshCluster } from '../../stores/cluster'
import { useStore } from '../../stores/createStore'
import { ClusterTopology } from './ClusterTopology'
import { DegradedBanner } from './DegradedBanner'
import { PairingForm } from './PairingForm'

/**
 * `/v1/system/cluster` is the only input. RuntimeMode picks the branch:
 *   single_node      -> PairingForm (empty state, real connect)
 *   hetero_pp_active -> Stage 0 / link / Stage 1 + layer bar
 *   degraded_local   -> amber recovery banner + the surviving topology
 */
export function ClusterView() {
  const { data, error, lastAt } = useStore(clusterStore)
  const [refreshing, setRefreshing] = useState(false)

  useEffect(() => {
    void refreshCluster()
  }, [])

  const refresh = async (): Promise<void> => {
    setRefreshing(true)
    await refreshCluster()
    setRefreshing(false)
  }

  return (
    <div className="scroll-y h-full p-3 sm:p-4">
      <div className="mb-3 flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <h2 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[var(--text-tertiary)]">
            Cluster mesh
          </h2>
          {data ? (
            <Badge tone={data.mode === 'degraded_local' ? 'approx' : 'neutral'}>{data.mode}</Badge>
          ) : null}
        </div>
        <Button
          variant="secondary"
          disabled={refreshing}
          onClick={() => void refresh()}
          icon={<RefreshCw size={12} strokeWidth={1.5} className={refreshing ? 'animate-spin' : ''} />}
        >
          Refresh
        </Button>
      </div>

      {error ? <ErrorBanner message={error} onRetry={() => void refresh()} /> : null}

      {!data && !error ? (
        <div className="flex flex-col gap-2">
          <Skeleton className="h-8 w-[220px]" />
          <Skeleton className="h-[180px] w-full" />
          <Skeleton className="h-[120px] w-full" />
        </div>
      ) : null}

      {data && data.mode === 'single_node' ? <PairingForm cluster={data} /> : null}

      {data && data.mode === 'hetero_pp_active' ? <ClusterTopology cluster={data} /> : null}

      {data && data.mode === 'degraded_local' ? (
        <div className="flex flex-col gap-3">
          <DegradedBanner cluster={data} />
          <ClusterTopology cluster={data} />
        </div>
      ) : null}

      {data ? (
        <p className="mt-3 flex items-center gap-1.5 text-[10px] text-[var(--text-tertiary)]">
          <Network size={11} strokeWidth={1.5} />
          <span className="tnum">loading_stage {data.loading_stage || '—'}</span>
          <span>·</span>
          <span>{lastAt > 0 ? `updated ${fmtRelative(lastAt)}` : 'waiting for first sample'}</span>
        </p>
      ) : null}
    </div>
  )
}
