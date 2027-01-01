import { useEffect, useRef, type ReactNode } from "react";
import { Link } from "react-router";
import { Disclosure } from "../../components/Disclosure";
import { StatusChip } from "../../components/StatusChip";
import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Digest } from "../../components/Digest";
import { ErrorPanel } from "../../components/ErrorPanel";
import { LoadingState } from "../../components/states";
import { useScenarioIfAny } from "./scenario";
import type { VersionRef } from "./api";
import type { Action, Loaded } from "./hooks";
import { words } from "./words";
import type { SfxError } from "../../api/errors";

/**
 * Says that what stands here was read earlier: the last read failed for a passing reason, or, without `error`, it is
 * being read again. Every place that keeps old content shows this one notice.
 */
export function OldContent({ label, error }: { label: string; error: SfxError | undefined }) {
  return (
    <Banner tone="warning">
      {error?.status === 401
        ? `What you see of ${label} was read before your token expired and is not current. Sign in again to read it again.`
        : `What you see of ${label} was read earlier and is not current. ${
            error ? "Reading it again failed." : "It is being read again."
          }`}
    </Banner>
  );
}

/** Loading, refusal or the content. */
export function Load<T>({
  state,
  label,
  retry = true,
  children,
}: {
  state: Loaded<T>;
  label: string;
  /** Whether a refusal offers to read again. */
  retry?: boolean;
  children: (data: T) => ReactNode;
}) {
  // A failure that will pass must not unmount what the person is filling in: the last content stays and says it is old.
  const old = state.stale === true && state.kept !== undefined;
  const expired = state.error?.status === 401;
  const failure = state.error ? (
    <>
      <ErrorPanel error={state.error} />
      {retry || old ? <Button onClick={state.reload}>Try again</Button> : null}
    </>
  ) : null;
  if (failure && !old) {
    return failure;
  }
  // While the same thing is read again its content stays, and with it the message of the action that caused it.
  const shown = old || state.loading ? state.kept : state.data;
  return state.loading && shown === undefined ? (
    <LoadingState label={label} />
  ) : (
    <>
      {old ? <OldContent label={label} error={state.error} /> : null}
      {old && !expired ? failure : null}
      {children(shown as T)}
    </>
  );
}

/**
 * The result stands next to the action, in a live region, and is brought into view. With `banner` a success is shown as
 * a banner (UXF-R0-15); otherwise it is the message of the live region.
 */
export function ActionFeedback({ action, banner = false }: { action: Action; banner?: boolean }) {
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
    <div ref={ref} tabIndex={-1} className={banner ? "action-result" : undefined}>
      <p role="status" className={banner ? "muted" : undefined}>
        {action.busy ? "Working…" : banner ? "" : action.message}
      </p>
      {banner && action.message ? <Banner tone="ok">{action.message}</Banner> : null}
      {action.blocked ? <Banner tone="danger">{action.blocked}</Banner> : null}
      {action.error ? <ErrorPanel error={action.error} /> : null}
    </div>
  );
}

export function Tech({ children }: { children: ReactNode }) {
  return <Disclosure summary="Technical details">{children}</Disclosure>;
}

export function Code({ value, text = words(value) }: { value: string; text?: string }) {
  return (
    <>
      {text} <code className="muted">({value})</code>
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

/** Heading, the sandbox label, and the links to the other views. */
export function ScreenFrame({
  title,
  scenarioId,
  stateKey,
  children,
}: {
  title: string;
  scenarioId: string;
  /** Changes after an action, so the scenario state in the head is read again. */
  stateKey?: number;
  children: ReactNode;
}) {
  const reload = useScenarioIfAny()?.reload;
  useEffect(() => {
    if (stateKey) {
      reload?.();
    }
  }, [stateKey, reload]);
  const base = `/scenarios/${encodeURIComponent(scenarioId)}`;
  return (
    <section aria-label={title}>
      <h1>{title}</h1>
      <p>
        <StatusChip tone="warning" label="Sandbox only" markInText />
      </p>
      <nav aria-label="Scenario records">
        <Link to={`${base}/timeline`}>Timeline</Link> <Link to={`${base}/dossier`}>Qualification and dossier</Link>{" "}
        <Link to={`${base}/mission`}>Mission</Link>
      </nav>
      {children}
    </section>
  );
}
