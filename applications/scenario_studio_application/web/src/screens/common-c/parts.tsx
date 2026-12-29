// Small shared parts of screens SCR-01 to SCR-06 and SCR-14.
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import type { SfxError } from "../../api/errors";
import { Banner } from "../../components/Banner";
import { ErrorPanel } from "../../components/ErrorPanel";
import { LoadingState } from "../../components/states";
import { asSfxError, type Loaded } from "./useLoad";

export interface Action {
  busy: boolean;
  done: string | undefined;
  error: SfxError | undefined;
  /** Runs one write; `work` returns the single success message. */
  run: (work: () => Promise<string>) => void;
}

export function useAction(): Action {
  const [state, setState] = useState<{ busy: boolean; done?: string; error?: SfxError }>({ busy: false });
  const running = useRef(false);
  const run = useCallback((work: () => Promise<string>) => {
    if (running.current) {
      return;
    }
    running.current = true;
    setState({ busy: true });
    work()
      .then(
        (done) => setState({ busy: false, done }),
        (error: unknown) => setState({ busy: false, error: asSfxError(error) }),
      )
      .finally(() => {
        running.current = false;
      });
  }, []);
  return { busy: state.busy, done: state.done, error: state.error, run };
}

/** The outcome, next to the action that caused it, brought into view and announced (UXF-R0-15). */
export function ActionResult({ action }: { action: Action }) {
  const ref = useRef<HTMLDivElement>(null);
  const { busy, done, error } = action;
  useEffect(() => {
    if (done || error) {
      ref.current?.scrollIntoView?.({ block: "nearest" });
    }
    if (error) {
      ref.current?.focus();
    }
  }, [done, error]);
  return (
    <div ref={ref} tabIndex={-1} className="action-result">
      <p role="status" className="muted">
        {busy ? "Working…" : ""}
      </p>
      {done ? <Banner tone="ok">{done}</Banner> : null}
      {error ? <ErrorPanel error={error} /> : null}
    </div>
  );
}

/** Loading, refusal or the content. */
export function Ready<T>({ load, label, children }: { load: Loaded<T>; label: string; children: (data: T) => ReactNode }) {
  if (load.error) {
    return <ErrorPanel error={load.error} />;
  }
  if (load.data === undefined) {
    return <LoadingState label={label} />;
  }
  return <>{children(load.data)}</>;
}

/** The version and the full digest of the record on screen. */
export function VersionLine({ name, record }: { name: string; record: { version: number; canonical_digest: string } }) {
  return (
    <p className="version-line">
      {name} version {record.version}. Digest <code className="full-digest">{record.canonical_digest}</code>
    </p>
  );
}

export function NeedsWorkspace() {
  return (
    <Banner tone="warning">
      The service needs a workspace ID. Sign out and sign in again with the workspace ID.
    </Banner>
  );
}
