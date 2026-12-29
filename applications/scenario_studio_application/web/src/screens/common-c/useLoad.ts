import { useCallback, useEffect, useState } from "react";
import { SfxError } from "../../api/errors";

export function asSfxError(error: unknown): SfxError {
  return error instanceof SfxError ? error : new SfxError("client.failure", "The screen could not do that.", 0);
}

export interface Loaded<T> {
  data: T | undefined;
  error: SfxError | undefined;
  loading: boolean;
  reload: () => void;
}

/** Reads once per change of `load` (keep it stable with useCallback) and on `reload`. */
export function useLoad<T>(load: (() => Promise<T>) | undefined): Loaded<T> {
  const [turn, setTurn] = useState(0);
  const [state, setState] = useState<{ data?: T; error?: SfxError; key?: unknown }>({});
  const reload = useCallback(() => setTurn((value) => value + 1), []);

  useEffect(() => {
    if (!load) {
      return;
    }
    let current = true;
    load().then(
      (data) => current && setState({ data, key: load }),
      (error: unknown) => current && setState((old) => ({ ...old, error: asSfxError(error), key: load })),
    );
    return () => {
      current = false;
    };
  }, [load, turn]);

  // While a newer read runs, the earlier answer stays on screen. A screen of another subject is remounted.
  return {
    data: state.data,
    error: state.key === load ? state.error : undefined,
    loading: Boolean(load) && state.key !== load,
    reload,
  };
}
