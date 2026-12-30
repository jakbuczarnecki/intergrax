import { useCallback, useEffect, useRef, useState } from "react";
import type { SfxError } from "../../api/errors";
import { useSession } from "../../auth/session";
import { asSfxError } from "../common-c/useLoad";
import type { Scope } from "./api";

export function useScope(scenarioId: string): Scope {
  const { client, workspace } = useSession();
  return { client, workspace, scenarioId };
}

export interface Loaded<T> {
  data: T | undefined;
  error: SfxError | undefined;
  loading: boolean;
  /** While the same key is read again: what was shown before. */
  kept?: T | undefined;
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
  const [answer, setAnswer] = useState<{ request: string; key?: string; data?: T; error?: SfxError }>({ request: "" });

  useEffect(() => {
    let current = true;
    loader.current().then(
      (data) => current && setAnswer({ request, key, data }),
      (error: unknown) => current && setAnswer({ request, error: asSfxError(error) }),
    );
    return () => {
      current = false;
    };
  }, [request, key]);

  const reload = useCallback(() => setTurn((value) => value + 1), []);
  const fresh = answer.request === request;
  return {
    data: fresh ? answer.data : undefined,
    error: fresh ? answer.error : undefined,
    loading: !fresh,
    // Only of the same key: the data of another run or version is never shown as this one.
    kept: !fresh && answer.key === key ? answer.data : undefined,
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
