// Unsaved input, kept in memory while the user moves between screens (UX 6.10).
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

interface Store {
  values: ReadonlyMap<string, unknown>;
  dirty: boolean;
  put: (key: string, value: unknown, unsaved: boolean) => void;
  /** Changes the value as it is at that moment; `undefined` as the result drops it. */
  change: (key: string, update: (value: unknown) => unknown, counts: (value: unknown) => boolean) => void;
  drop: (key: string) => void;
}

const DraftContext = createContext<Store | null>(null);

export function DraftProvider({ children }: { children: ReactNode }) {
  const [entries, setEntries] = useState<ReadonlyMap<string, { value: unknown; unsaved: boolean }>>(new Map());
  const put = useCallback((key: string, value: unknown, unsaved: boolean) => {
    setEntries((current) => new Map(current).set(key, { value, unsaved }));
  }, []);
  const change = useCallback((key: string, update: (value: unknown) => unknown, counts: (value: unknown) => boolean) => {
    setEntries((current) => {
      const next = new Map(current);
      const value = update(current.get(key)?.value);
      if (value === undefined) {
        next.delete(key);
      } else {
        next.set(key, { value, unsaved: counts(value) });
      }
      return next;
    });
  }, []);
  const drop = useCallback((key: string) => {
    setEntries((current) => {
      const next = new Map(current);
      next.delete(key);
      return next;
    });
  }, []);
  const dirty = [...entries.values()].some((entry) => entry.unsaved);

  useEffect(() => {
    if (!dirty) {
      return;
    }
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  const store = useMemo(
    () => ({ values: new Map([...entries].map(([key, entry]) => [key, entry.value])), dirty, put, change, drop }),
    [entries, dirty, put, change, drop],
  );
  return <DraftContext.Provider value={store}>{children}</DraftContext.Provider>;
}

function useStore(): Store {
  const store = useContext(DraftContext);
  if (!store) {
    throw new Error("drafts need a DraftProvider");
  }
  return store;
}

export const useUnsavedInput = () => useStore().dirty;

/** Input that survives navigation; `unsaved: false` remembers a server answer without warning. */
export function useDraft<T>(key: string, initial: T, { unsaved = true }: { unsaved?: boolean } = {}) {
  const { values, put, drop } = useStore();
  const value = values.has(key) ? (values.get(key) as T) : initial;
  const startsEmpty = initial === "";
  const set = useCallback(
    // A text that was erased again is nothing the person could lose.
    (next: T) => (startsEmpty && next === "" ? drop(key) : put(key, next, unsaved)),
    [key, put, drop, unsaved, startsEmpty],
  );
  const clear = useCallback(() => drop(key), [key, drop]);
  return [value, set, clear, values.has(key)] as const;
}

/** Drops a draft once it was stored, unless the person wrote on while it was being stored. */
export function useDraftStored<T>(key: string) {
  const change = useDraftChange<T>(key);
  return useCallback((sent: T) => change((current) => (current === sent ? undefined : current)), [change]);
}

const always = () => true;

/**
 * Changes one draft as it is when the change happens, for work that ends after the screen was drawn. `counts` says
 * whether the result is input the person would lose; it has to be the same function at every drawing.
 */
export function useDraftChange<T>(key: string, counts: (value: T) => boolean = always) {
  const { change } = useStore();
  return useCallback(
    (update: (current: T | undefined) => T | undefined) =>
      change(key, (value) => update(value as T | undefined), (value) => counts(value as T)),
    [change, key, counts],
  );
}
