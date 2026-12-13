// The ClusterHead bring-up ladder, in the order `ModelSupervisor::run_cluster_connect`
// publishes it (see serve/model_supervisor.hpp). The console renders exactly these
// strings — nothing is inferred from timers.

export const CONNECT_STAGES = [
  'draining',
  'connecting_peer',
  'handshaking',
  'loading_weights',
  'awaiting_tail',
  'ready',
] as const

export type ConnectStage = (typeof CONNECT_STAGES)[number]

/** Index into `CONNECT_STAGES`, or -1 for states like `empty` / `failed`. */
export function stageIndex(stage: string): number {
  return CONNECT_STAGES.findIndex((entry) => entry === stage)
}

/** `draining` -> `Draining`, `connecting_peer` -> `Connecting peer`. */
export function stageLabel(stage: string): string {
  const words = stage.replace(/_/g, ' ')
  return words.charAt(0).toUpperCase() + words.slice(1)
}

