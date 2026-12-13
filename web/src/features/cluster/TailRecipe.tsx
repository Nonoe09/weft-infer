import { CopyButton } from '../../components/CodeBlock'
import { Card, SectionTitle } from '../../components/controls'

/** Live mirror of the pairing form: the tail command is derived, never typed twice. */
export function TailRecipe({ command }: { command: string }) {
  return (
    <Card className="flex min-w-0 flex-col p-3">
      <SectionTitle right={<CopyButton text={command} label="copy" />}>Tail command</SectionTitle>
      <p className="mb-2 text-[11px] leading-relaxed text-[var(--text-secondary)]">
        Run this on the second machine with the same checkpoint bytes and the same psk, then
        press Connect Cluster. It reacts to the form as you type.
      </p>
      <pre className="scroll-y rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-all text-[var(--text-secondary)]">
        {command}
      </pre>
      <p className="mt-2 text-[10px] leading-relaxed text-[var(--text-tertiary)]">
        The tail binds the port above and waits for a head; --pp-allow-reconnect keeps its
        transcript across an epoch bump.
      </p>
    </Card>
  )
}
