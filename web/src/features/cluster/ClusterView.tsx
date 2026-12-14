import { Network, RefreshCw } from 'lucide-react'
import { useEffect, useState } from 'react'

import { Badge, Button } from '../../components/controls'
import { ErrorBanner, Skeleton } from '../../components/feedback'
import { useI18n } from '../../i18n'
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
  const { t } = useI18n()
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
    <div className="loom-page" data-view="cluster">
      <div className="loom-page-head">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <h1 className="text-[15px] font-semibold tracking-[-0.01em] text-[var(--text-primary)]">
            {t('Cluster mesh')}
          </h1>
          {data ? (
            <Badge tone={data.mode === 'degraded_local' ? 'approx' : 'neutral'}>
              {t(data.mode)}
            </Badge>
          ) : null}
        </div>
        <Button
          variant="secondary"
          disabled={refreshing}
          onClick={() => void refresh()}
          icon={<RefreshCw size={12} strokeWidth={1.5} className={refreshing ? 'animate-spin' : ''} />}
        >
          {t('Refresh')}
        </Button>
      </div>

      {error ? <ErrorBanner message={error} onRetry={() => void refresh()} /> : null}

      {!data && !error ? (
        <div className="flex min-w-0 flex-col gap-2">
          <Skeleton className="h-8 w-[220px]" />
          <Skeleton className="h-[180px] w-full" />
          <Skeleton className="h-[120px] w-full" />
        </div>
      ) : null}

      {data && data.mode === 'single_node' ? <PairingForm cluster={data} /> : null}
      {data && data.mode === 'hetero_pp_active' ? <ClusterTopology cluster={data} /> : null}
      {data && data.mode === 'degraded_local' ? (
        <div className="flex min-w-0 flex-col gap-3">
          <DegradedBanner cluster={data} />
          <ClusterTopology cluster={data} />
        </div>
      ) : null}

      {data ? (
        <p className="loom-soft-note flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-1">
          <Network size={11} strokeWidth={1.5} className="flex-none" />
          <span className="tnum">
            {t('loading_stage')} {data.loading_stage || '—'}
          </span>
          <span>·</span>
          <span className="min-w-0 truncate">
            {lastAt > 0
              ? t('updated {time}', { time: fmtRelative(lastAt) })
              : t('waiting for first sample')}
          </span>
        </p>
      ) : null}
    </div>
  )
}
