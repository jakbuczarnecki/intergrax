import { useCallback, useEffect, useRef, useState } from "react";
import { SfxError } from "../../api/errors";
import { useSession } from "../../auth/session";
import type { Scope } from "./api";

export function useScope(scenarioId: string): Scope {
  const { client, workspace } = useSession();
  return { client, workspace, scenarioId };
}

function asSfxError(error: unknown): SfxError {
  return error instanceof SfxError ? error : new SfxError("client.failure", "The screen could not do that.", 0);
}

/**
 * An expired token, a lost connection or a service that is down says nothing about the content: what was read stays. A
 * refusal (no permission, not found) takes it away.
 */
const isPassing = ({ status }: SfxError) => status === 401 || status === 0 || status === 429 || status >= 500;

/** A read the old token was refused for runs again once the person signed in again. */
function useReadAfterRenewal(error: SfxError | undefined, reload: () => void) {
  const { renewals } = useSession();
  const seen = useRef(renewals);
  useEffect(() => {
    if (seen.current !== renewals) {
      seen.current = renewals;
      if (error?.status === 401) {
        reload();
      }
    }
  }, [renewals, error, reload]);
}

export interface Loaded<T> {
  data: T | undefined;
  error: SfxError | undefined;
  loading: boolean;
  /** What was read before, while the same key is read again and while the new read fails for a passing reason. */
  kept?: T | undefined;
  /** The last answer was a failure, so what is kept is old, also while it is read again. */
  stale?: boolean;
  reload: () => void;
}

/** Runs `load` again when `key` changes or on `reload`; an older answer never replaces a newer one. */
export function useLoad<T>(key: string, load: () => Promise<T>): Loaded<T> {
  const loader = useRef(load);
  // Declared before the loading effect, so that effect sees the current loader.
  useEffect(() => {
    loader.current = load;
  });
  const [turn, setTurn] = useState(0);
  const request = `${turn} ${key}`;
  type Answer = { request: string; key?: string; data?: T | undefined; error?: SfxError };
  const [answer, setAnswer] = useState<Answer>({ request: "" });

  useEffect(() => {
    let current = true;
    loader.current().then(
      (data) => current && setAnswer({ request, key, data }),
      (thrown: unknown) => {
        const error = asSfxError(thrown);
        const keep = (old: typeof answer) => (isPassing(error) && old.key === key ? old.data : undefined);
        if (current) {
          setAnswer((old) => ({ request, key, error, data: keep(old) }));
        }
      },
    );
    return () => {
      current = false;
    };
  }, [request, key]);

  const reload = useCallback(() => setTurn((value) => value + 1), []);
  const fresh = answer.request === request;
  useReadAfterRenewal(fresh ? answer.error : undefined, reload);
  const refused = fresh && answer.error !== undefined;
  return {
    data: fresh && !refused ? answer.data : undefined,
    error: fresh ? answer.error : undefined,
    loading: !fresh,
    // Only of the same key: the data of another run or version is never shown as this one.
    kept: (!fresh || refused) && answer.key === key ? answer.data : undefined,
    stale: answer.key === key && answer.error !== undefined,
    reload,
  };
}

/**
 * Reads once per change of `load` (keep it stable with useCallback) and on `reload`. Unlike `useLoad`, the earlier answer
 * stays in `data` while a newer read runs, so a screen of another subject has to be remounted.
 */
export function useLatest<T>(load: (() => Promise<T>) | undefined): Loaded<T> {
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
      (error: unknown) => {
        if (!current) {
          return;
        }
        const failure = asSfxError(error);
        // A refusal ends the earlier answer for good: it must not come back while the next read runs.
        setState((old) => ({ ...(isPassing(failure) ? old : {}), error: failure, key: load }));
      },
    );
    return () => {
      current = false;
    };
  }, [load, turn]);

  const read = Boolean(load) && state.key === load;
  useReadAfterRenewal(read ? state.error : undefined, reload);
  return {
    data: state.data,
    error: state.key === load ? state.error : undefined,
    loading: !read,
    kept: state.data,
    stale: state.error !== undefined,
    reload,
  };
}

export interface Action {
  busy: boolean;
  error: SfxError | undefined;
  /** The one message of the last successful action. */
  message: string | undefined;
  /** A reason why the action was not sent. */
  blocked: string | undefined;
  run: (work: () => Promise<string | { blocked: string }>) => void;
}

export function useAction(): Action {
  const [state, setState] = useState<Pick<Action, "busy" | "error" | "message" | "blocked">>({
    busy: false,
    error: undefined,
    message: undefined,
    blocked: undefined,
  });
  const running = useRef(false);
  const run = useCallback<Action["run"]>((work) => {
    if (running.current) {
      return;
    }
    running.current = true;
    setState({ busy: true, error: undefined, message: undefined, blocked: undefined });
    const done = (next: Partial<Action>) => {
      running.current = false;
      setState({ busy: false, error: undefined, message: undefined, blocked: undefined, ...next });
    };
    work().then(
      (result) => done(typeof result === "string" ? { message: result } : { blocked: result.blocked }),
      (error: unknown) => done({ error: asSfxError(error) }),
    );
  }, []);
  return { ...state, run };
}
