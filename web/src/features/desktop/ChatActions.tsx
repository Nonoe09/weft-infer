// Small transcript actions, kept out of DesktopChat so that file stays inside its line
// budget: revert one turn, or re-run the last prompt.

import { RefreshCw, RotateCcw } from 'lucide-react'

export function RevertAction({
  turnId,
  reverted,
  busy,
  onClick,
}: {
  turnId: string
  reverted: boolean
  busy: boolean
  onClick: () => void
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={reverted || busy}
      className="inline-flex w-fit items-center gap-1 text-[10px] text-[var(--text-tertiary)] hover:text-[var(--text-primary)] disabled:opacity-50"
      title={reverted ? 'This turn has already been reverted' : `Restore every file turn ${turnId.slice(-6)} changed`}
    >
      <RotateCcw size={11} strokeWidth={1.5} />
      {reverted ? 'Reverted' : busy ? 'reverting…' : 'Revert turn'}
    </button>
  )
}

export function RegenerateAction({ busy, onClick }: { busy: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={busy}
      className="inline-flex w-fit items-center gap-1 self-center text-[10px] text-[var(--text-tertiary)] hover:text-[var(--text-primary)] disabled:opacity-50"
      title="Discard the last answer and ask again"
    >
      <RefreshCw size={11} strokeWidth={1.5} />
      {busy ? 'regenerating…' : 'Regenerate'}
    </button>
  )
}
