// Browser workspace: the shared Loom shell provides navigation; this surface owns chat.
import { useStore } from '../../stores/createStore'
import { telemetryStore } from '../../stores/telemetry'
import { ChatStream } from './ChatStream'
import { Composer } from './Composer'
import { LoadCard } from './LoadCard'

export function WorkspaceView() {
  const telemetry = useStore(telemetryStore)
  const loaded = telemetry.data?.state.loaded === true
  const phase = telemetry.data?.state.phase ?? 'empty'

  return (
    <section className="loom-workspace">
      {loaded ? (
        <>
          <ChatStream />
          <Composer />
        </>
      ) : (
        <div className="loom-scroll min-h-0 flex-1 p-4 sm:p-6">
          <LoadCard />
          {phase === 'failed' ? (
            <p className="mx-auto mt-3 max-w-[560px] text-[11px] text-[var(--error-text)]">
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
  )
}
