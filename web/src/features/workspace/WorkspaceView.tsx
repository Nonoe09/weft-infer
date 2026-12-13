import { useStore } from '../../stores/createStore'
import { telemetryStore } from '../../stores/telemetry'
import { ChatStream } from './ChatStream'
import { Composer } from './Composer'
import { LoadCard } from './LoadCard'
import { SessionRail } from './SessionRail'

export function WorkspaceView() {
  const telemetry = useStore(telemetryStore)
  const loaded = telemetry.data?.state.loaded === true
  const phase = telemetry.data?.state.phase ?? 'empty'

  return (
    <div className="flex h-full min-h-0">
      <SessionRail />
      <section className="flex min-w-0 flex-1 flex-col">
        {loaded ? (
          <>
            <ChatStream />
            <Composer />
          </>
        ) : (
          <div className="scroll-y min-h-0 flex-1 p-6">
            <LoadCard />
            {phase === 'failed' ? (
              <p className="mx-auto mt-3 max-w-[560px] text-[11px] text-[var(--error)]">
                last load failed: {telemetry.data?.state.message}
              </p>
            ) : null}
            {phase === 'loading' ? (
              <p className="mx-auto mt-3 max-w-[560px] text-[11px] text-[var(--text-tertiary)]">
                loading {telemetry.data?.state.message}…
              </p>
            ) : null}
          </div>
        )}
      </section>
    </div>
  )
}
