import { sharedTexts } from "../../language/catalog/shared";
import { useTexts } from "../../language/context";
import { useEffect, useRef, type ReactNode } from "react";
import { Link } from "react-router";
import { Disclosure } from "../../components/Disclosure";
import { StatusChip } from "../../components/StatusChip";
import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Digest } from "../../components/Digest";
import { ErrorPanel } from "./ErrorPanel";
import { LoadingState } from "../../components/states";
import { useScenarioIfAny } from "./scenario";
import type { VersionRef } from "./api";
import type { Action, Loaded } from "./hooks";
import { useWords } from "./words";
import type { SfxError } from "../../api/errors";

/**
 * Says that what stands here was read earlier: the last read failed for a passing reason, or, without `error`, it is
 * being read again. Every place that keeps old content shows this one notice.
 */
export function OldContent({ label, error }: { label: string; error: SfxError | undefined }) {
  const t = useTexts(sharedTexts);
  return (
    <Banner tone="warning">
      {error?.status === 401 ? t.oldExpired(label) : error ? t.oldFailed(label) : t.oldReading(label)}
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
  const t = useTexts(sharedTexts);
  // A failure that will pass must not unmount what the person is filling in: the last content stays and says it is old.
  const old = state.stale === true && state.kept !== undefined;
  const expired = state.error?.status === 401;
  const failure = state.error ? (
    <>
      <ErrorPanel error={state.error} />
      {retry || old ? <Button onClick={state.reload}>{t.tryAgain}</Button> : null}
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
  const t = useTexts(sharedTexts);
  const shown = action.message ?? action.blocked ?? action.error;
  // The result of an action takes the focus, also a success: a decision is not left unannounced.
  useEffect(() => {
    if (shown) {
      ref.current?.scrollIntoView?.({ block: "nearest" });
      ref.current?.focus();
    }
  }, [shown]);
  return (
    <div ref={ref} tabIndex={-1} className={banner ? "action-result" : undefined}>
      <p role="status" className={banner ? "muted" : undefined}>
        {action.busy ? t.working : banner ? "" : action.message}
      </p>
      {banner && action.message ? <Banner tone="ok">{action.message}</Banner> : null}
      {action.blocked ? <Banner tone="danger">{action.blocked}</Banner> : null}
      {action.error ? <ErrorPanel error={action.error} /> : null}
    </div>
  );
}

export function Tech({ children }: { children: ReactNode }) {
  const t = useTexts(sharedTexts);
  return <Disclosure summary={t.technicalDetails}>{children}</Disclosure>;
}

export function Code({ value, text }: { value: string; text?: string }) {
  const { words } = useWords();
  return (
    <>
      {text ?? words(value)} <code className="muted">({value})</code>
    </>
  );
}

export function NotAvailable({ what, why }: { what: string; why: ReactNode }) {
  const t = useTexts(sharedTexts);
  return (
    <p className="muted">
      {t.notAvailable(what, "")}
      {why}
    </p>
  );
}

export function RefLine({ reference }: { reference: VersionRef }) {
  const t = useTexts(sharedTexts);
  return (
    <>
      {t.version} {reference.version} <Digest value={reference.canonical_digest} />
    </>
  );
}

/** The version and the full digest of the record on screen. */
export function VersionLine({ name, record }: { name: string; record: { version: number; canonical_digest: string } }) {
  const t = useTexts(sharedTexts);
  return (
    <p className="version-line">
      {name} {t.version} {record.version}. {t.digest} <code className="full-digest">{record.canonical_digest}</code>
    </p>
  );
}

export function NeedsWorkspace() {
  const t = useTexts(sharedTexts);
  return <Banner tone="warning">{t.needsWorkspace}</Banner>;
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
  const t = useTexts(sharedTexts);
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
        <StatusChip tone="warning" label={t.sandboxOnly} markInText />
      </p>
      <nav aria-label={t.records}>
        <Link to={`${base}/path`}>{t.path}</Link> <Link to={`${base}/timeline`}>{t.timeline}</Link> <Link to={`${base}/dossier`}>{t.dossier}</Link>{" "}
        <Link to={`${base}/mission`}>{t.mission}</Link> <Link to={`${base}/proposal`}>{t.proposal}</Link>{" "}
        <Link to={`${base}/measurement`}>{t.measurement}</Link>{" "}
        <Link to={`${base}/operation`}>{t.operation}</Link>{" "}
        <Link to={`${base}/monitoring`}>{t.monitoring}</Link>{" "}
        <Link to={`${base}/results`}>{t.results}</Link>
      </nav>
      {children}
    </section>
  );
}
