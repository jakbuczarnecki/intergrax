// The two human acts of sandbox qualification: a person states the checks and the verdict of an evaluated run, and
// another person certifies exactly the record they reviewed. Studio states no check and no verdict itself.
import { useState } from "react";
import { Checkbox } from "../../components/Checkbox";
import { SelectField } from "../../components/SelectField";
import { TextArea } from "../../components/TextArea";
import { TextField } from "../../components/TextField";
import { Button } from "../../components/Button";
import { Dialog } from "../../components/Dialog";
import type { Schemas, Scope } from "../shared/api";
import { versionRef } from "../shared/authoring";
import { useDraft, useDraftStored } from "../shared/drafts";
import { useAction } from "../shared/hooks";
import { ActionFeedback, Tech } from "../shared/parts";
import { CHECK_IDS, checkStatusWords, words, type CheckId } from "../shared/words";
import { listRuns, type RunIds } from "../shared/runIds";
import { limitationText } from "../shared/serverCodes";

type Status = Schemas["QualificationCheck"]["status"];
type Qualification = Schemas["ScenarioQualificationRecord"];

const STATUSES = [
  ["", "Not stated"],
  ...(["PASS", "FAIL", "NOT_APPLICABLE", "BLOCKED"] as const).map((status) => [status, checkStatusWords(status)] as const),
] as const;

const VERDICTS = [
  ["", "Choose"],
  ...(["PASS", "FAIL"] as const).map((verdict) => [verdict, words(verdict)] as const),
] as const;

interface Stated {
  status: Status | "";
  evidence: string;
}

interface Draft {
  checks: Partial<Record<CheckId, Stated>>;
  verdict: "PASS" | "FAIL" | "";
  limitations: string;
}

const EMPTY: Draft = { checks: {}, verdict: "", limitations: "" };

/** What the person states about one run. */
function Statement({ draft, onChange }: { draft: Draft; onChange: (draft: Draft) => void }) {
  const { checks, verdict, limitations } = draft;
  return (
    <>
      {CHECK_IDS.map((id) => {
        const entry = checks[id] ?? { status: "", evidence: "" };
        const set = (next: Stated) => onChange({ ...draft, checks: { ...checks, [id]: next } });
        return (
          <div key={id}>
            <SelectField
              label={words(id)}
              value={entry.status}
              options={STATUSES}
              onChange={(status) => set({ ...entry, status: status as Status | "" })}
            />
            {entry.status ? (
              <TextField
                label={`Evidence: ${words(id)} (optional)`}
                type="text"
                value={entry.evidence}
                onChange={(evidence) => set({ ...entry, evidence })}
              />
            ) : null}
          </div>
        );
      })}
      <SelectField
        label="Verdict"
        value={verdict}
        options={VERDICTS}
        onChange={(chosen) => onChange({ ...draft, verdict: chosen as Draft["verdict"] })}
      />
      <TextArea label="Known limitations, one per line (optional)" value={limitations} onChange={(text) => onChange({ ...draft, limitations: text })} />
    </>
  );
}

export function RecordQualification({
  scope,
  ids,
  missing,
  state,
  onRecorded,
}: {
  scope: Scope;
  ids: RunIds;
  missing: string | undefined;
  /** The lifecycle state the server gave. */
  state: string | undefined;
  onRecorded: () => void;
}) {
  const runId = ids.runId.trim();
  // Of one run: what was stated about another run is never recorded for this one.
  const key = `qualification ${scope.scenarioId} ${runId}`;
  const [draft, setDraft] = useDraft<Draft>(key, EMPTY);
  const stored = useDraftStored<Draft>(key);
  const { checks, verdict, limitations } = draft;
  const action = useAction();
  const stated = CHECK_IDS.flatMap((id) => {
    const entry = checks[id];
    return entry?.status ? [{ check_id: id, status: entry.status, evidence_ref: entry.evidence.trim() || null }] : [];
  });
  const failed = stated.some((item) => item.status === "FAIL" || item.status === "BLOCKED");

  return (
    <section aria-label="Record a qualification">
      <h2>Record a qualification</h2>
      <p>
        A person states what was checked on an evaluated run and the verdict. It is recorded in your name. A pass needs a
        passing evaluation and no failed or blocked check. Checks left as "Not stated" are listed in the record as a
        known limitation. Sandbox only.
      </p>
      {runId ? <Statement draft={draft} onChange={setDraft} /> : null}
      <Button
        authority="L2"
        disabledReason={
          state !== "SANDBOX_TESTED"
            ? "A qualification is recorded while the scenario is sandbox tested: evaluate a run of the current build first."
            : (missing ??
              (stated.length === 0
                ? "State at least one check."
                : !verdict
                  ? "Choose the verdict."
                  : verdict === "PASS" && failed
                    ? "A pass cannot have a failed or blocked check."
                    : undefined))
        }
        onClick={() =>
          action.run(async () => {
            const run = (await listRuns(scope)).find((item) => item.run_id === runId);
            if (!run?.job_id) {
              return { blocked: "The server names no build job for this run." };
            }
            await scope.client.call(
              "record_qualification",
              {
                workspace_id: scope.workspace,
                scenario_id: scope.scenarioId,
                job_id: run.job_id,
                run_id: runId,
                mission_id: ids.missionId.trim(),
                candidate_id: ids.candidateId.trim(),
                checks: stated as Schemas["QualificationCheck"][],
                verdict: verdict as "PASS" | "FAIL",
                limitations: [...new Set(limitations.split("\n").map((line) => line.trim()).filter(Boolean))].sort(),
              },
              { workspace: scope.workspace },
            );
            stored(draft);
            onRecorded();
            return "The qualification is recorded.";
          })
        }
      >
        Record the qualification
      </Button>
      <ActionFeedback action={action} />
    </section>
  );
}

/** Offered on a passed, not yet certified record; the person certifies the version and digest shown. */
export function Certify({ scope, record, onCertified }: { scope: Scope; record: Qualification; onCertified: () => void }) {
  const [asking, setAsking] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  const action = useAction();

  function certify() {
    setAsking(false);
    action.run(async () => {
      await scope.client.call(
        "certify_sandbox",
        {
          workspace_id: scope.workspace,
          scenario_id: scope.scenarioId,
          qualification_ref: versionRef(record),
          reviewed_digest: record.canonical_digest,
          decision_proposal: null,
        },
        { workspace: scope.workspace },
      );
      onCertified();
      return "The sandbox qualification is certified.";
    });
  }

  return (
    <div>
      <Button
        authority="L2"
        onClick={() => {
          setConfirmed(false);
          setAsking(true);
        }}
      >
        Certify in the sandbox
      </Button>
      <p className="muted">
        A second person certifies. The server refuses whoever built the package, wrote the design or recorded this
        qualification.
      </p>
      <Dialog open={asking} title="Certify this qualification" onClose={() => setAsking(false)}>
        <p>
          Version {record.version} of the qualification, verdict {words(record.verdict).toLowerCase()},{" "}
          {record.checks.length} checks stated, built by {record.implementer.principal_id}. Sandbox only; it does not
          certify production.
        </p>
        {record.limitations.length > 0 ? (
          <>
            <p>Known limitations of this record:</p>
            <ul>
              {record.limitations.map((text) => (
                <li key={text} className="user-text">
                  {limitationText(text)}
                </li>
              ))}
            </ul>
          </>
        ) : null}
        <Tech>
          <p>
            Digest <code>{record.canonical_digest}</code>
          </p>
        </Tech>
        <Checkbox checked={confirmed} onChange={setConfirmed}>
          {" "}
          I reviewed this record and I certify it
        </Checkbox>
        <p>
          <Button disabledReason={confirmed ? undefined : "Tick the confirmation first."} onClick={certify}>
            Certify version {record.version}
          </Button>
        </p>
      </Dialog>
      <ActionFeedback action={action} />
    </div>
  );
}
