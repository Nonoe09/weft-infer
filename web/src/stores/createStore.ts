import { useSyncExternalStore } from 'react'

export interface Store<T> {
  get: () => T
  set: (updater: (state: T) => T) => void
  subscribe: (listener: () => void) => () => void
}

/** Minimal external store: one source of truth, no context providers, no library. */
export function createStore<T>(initial: T): Store<T> {
  let state = initial
  const listeners = new Set<() => void>()
  return {
    get: () => state,
    set: (updater) => {
      state = updater(state)
      for (const listener of listeners) listener()
    },
    subscribe: (listener) => {
      listeners.add(listener)
      return () => {
        listeners.delete(listener)
      }
    },
  }
}

export function useStore<T>(store: Store<T>): T {
  return useSyncExternalStore(store.subscribe, store.get, store.get)
}
