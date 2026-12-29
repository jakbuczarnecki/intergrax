import { useEffect, useRef, type ReactNode } from "react";
import { Link } from "react-router";
import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Digest } from "../../components/Digest";
import { ErrorPanel } from "../../components/ErrorPanel";
import { LoadingState } from "../../components/states";
import { StatusChip } from "../../components/StatusChip";
import { lifecycleHead, type VersionRef } from "./api";
import { useLoad, useScope, type Action, type Loaded } from "./hooks";
import { words } from "./words";

export function Load<T>({ state, label, children }: { state: Loaded<T>; label: string; children: (data: T) => ReactNode }) {
  if (state.error) {
    return (
      <>
        <ErrorPanel error={state.error} />
        <Button onClick={state.reload}>Try again</Button>
      </>
    );
  }
  return state.loading ? <LoadingState label={label} /> : <>{children(state.data as T)}</>;
}

/** The result stands next to the action, in a live region, and is brought into view. */
export function ActionFeedback({ action }: { action: Action }) {
  const ref = useRef<HTMLDivElement>(null);
  const shown = action.message ?? action.blocked ?? action.error;
  useEffect(() => {
    if (shown) {
      ref.current?.scrollIntoView?.({ block: "nearest" });
      if (typeof shown !== "string" || action.blocked) {
        ref.current?.focus();
      }
    }
  }, [shown, action.blocked]);
  return (
    <div ref={ref} tabIndex={-1}>
      <p role="status">{action.busy ? "Working…" : action.message}</p>
      {action.blocked ? <Banner tone="danger">{action.blocked}</Banner> : null}
      {action.error ? <ErrorPanel error={action.error} /> : null}
    </div>
  );
}

export function Tech({ children }: { children: ReactNode }) {
  return (
    <details>
      <summary>Technical details</summary>
      {children}
    </details>
  );
}

export function Code({ value }: { value: string }) {
  return (
    <>
      {words(value)} <code className="muted">({value})</code>
    </>
  );
}

export function NotAvailable({ what, why }: { what: string; why: string }) {
  return (
    <p className="muted">
      {what}: not available. {why}
    </p>
  );
}

export function RefLine({ reference }: { reference: VersionRef }) {
  return (
    <>
      version {reference.version} <Digest value={reference.canonical_digest} />
    </>
  );
}

function ScenarioState({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const head = useLoad(`state ${scope.workspace} ${scenarioId}`, () => lifecycleHead(scope));
  return (
    <Load state={head} label="the scenario state">
      {(record) =>
        record ? (
          <p>
            <StatusChip tone="info" label={`Scenario state: ${words(record.to)}`} />
          </p>
        ) : (
          <NotAvailable what="Scenario state" why="No lifecycle record exists yet." />
        )
      }
    </Load>
  );
}

/** Heading, the sandbox label, the state from the lifecycle record and the links to the other views. */
export function ScreenFrame({
  title,
  scenarioId,
  stateKey,
  children,
}: {
  title: string;
  scenarioId: string;
  /** Changes after an action, so the state is read again. */
  stateKey?: number;
  children: ReactNode;
}) {
  const base = `/scenarios/${encodeURIComponent(scenarioId)}`;
  return (
    <section aria-label={title}>
      <h1>{title}</h1>
      <p>
        <span className="chip tone-warning">! Sandbox only</span>
      </p>
      <ScenarioState key={stateKey} scenarioId={scenarioId} />
      <nav aria-label="Scenario records">
        <Link to={`${base}/timeline`}>Timeline</Link> <Link to={`${base}/dossier`}>Qualification and dossier</Link>
      </nav>
      {children}
    </section>
  );
}
