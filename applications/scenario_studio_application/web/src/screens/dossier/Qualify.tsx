// The two human acts of sandbox qualification: a person states the checks and the verdict of an evaluated run, and
// another person certifies exactly the record they reviewed. Studio states no check and no verdict itself.
import { useState } from "react";
import { Button } from "../../components/Button";
import { Dialog } from "../../components/Dialog";
import { Field } from "../../components/Field";
import type { Schemas, Scope } from "../shared/api";
import { versionRef } from "../shared/authoring";
import { useAction } from "../shared/hooks";
import { ActionFeedback, Tech } from "../shared/parts";
import { listRuns, type RunIds } from "../shared/runIds";

type CheckId = Schemas["QualificationCheck"]["check_id"];
type Status = Schemas["QualificationCheck"]["status"];
type Qualification = Schemas["ScenarioQualificationRecord"];

const CHECKS: readonly (readonly [CheckId, string])[] = [
  ["HO-1", "The delivered files match the approved design"],
  ["HO-2", "A person submitted the engineering request"],
  ["HO-3", "The build job is linked, not copied"],
  ["HO-4", "The package passes the architecture and security gates"],
  ["HO-5", "Failed and paused builds are shown as they are"],
  ["HO-6", "Merging the generated code stays a person's act"],
  ["HO-7", "The evidence names exact versions"],
  ["ARCHITECTURE_CONFORMANCE", "Architecture conformance"],
  ["TEST_PLAN", "Test plan"],
  ["SAST", "Code security scan"],
  ["DEPENDENCY_AUDIT", "Dependency audit"],
  ["WORKSPACE_ISOLATION", "Workspace isolation"],
  ["NETWORK_RESTRICTION", "Network restriction"],
  ["SAFE_TOOLS", "Safe tools"],
  ["NO_SELF_ESCALATION", "No self-escalation"],
];

interface Stated {
  status: Status | "";
  evidence: string;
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
  const [checks, setChecks] = useState<Partial<Record<CheckId, Stated>>>({});
  const [verdict, setVerdict] = useState<"PASS" | "FAIL" | "">("");
  const [limitations, setLimitations] = useState("");
  const action = useAction();
  const stated = CHECKS.flatMap(([id]) => {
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
      {CHECKS.map(([id, text]) => {
        const entry = checks[id] ?? { status: "", evidence: "" };
        const set = (next: Stated) => setChecks({ ...checks, [id]: next });
        return (
          <div key={id}>
            <Field label={`${text} (${id})`}>
              {(control) => (
                <select
                  {...control}
                  value={entry.status}
                  onChange={(event) => set({ ...entry, status: event.target.value as Status | "" })}
                >
                  <option value="">Not stated</option>
                  <option value="PASS">Passed</option>
                  <option value="FAIL">Failed</option>
                  <option value="NOT_APPLICABLE">Not applicable</option>
                  <option value="BLOCKED">Could not be checked</option>
                </select>
              )}
            </Field>
            {entry.status ? (
              <Field label={`Evidence of ${id} (optional)`}>
                {(control) => (
                  <input {...control} type="text" value={entry.evidence} onChange={(e) => set({ ...entry, evidence: e.target.value })} />
                )}
              </Field>
            ) : null}
          </div>
        );
      })}
      <Field label="Verdict">
        {(control) => (
          <select {...control} value={verdict} onChange={(event) => setVerdict(event.target.value as "PASS" | "FAIL" | "")}>
            <option value="">Choose</option>
            <option value="PASS">Pass</option>
            <option value="FAIL">Fail</option>
          </select>
        )}
      </Field>
      <Field label="Known limitations, one per line (optional)">
        {(control) => <textarea {...control} value={limitations} onChange={(event) => setLimitations(event.target.value)} />}
      </Field>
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
            const run = (await listRuns(scope)).find((item) => item.run_id === ids.runId.trim());
            if (!run?.job_id) {
              return { blocked: "The server names no build job for this run." };
            }
            await scope.client.call(
              "record_qualification",
              {
                workspace_id: scope.workspace,
                scenario_id: scope.scenarioId,
                job_id: run.job_id,
                run_id: ids.runId.trim(),
                mission_id: ids.missionId.trim(),
                candidate_id: ids.candidateId.trim(),
                checks: stated as Schemas["QualificationCheck"][],
                verdict: verdict as "PASS" | "FAIL",
                limitations: [...new Set(limitations.split("\n").map((line) => line.trim()).filter(Boolean))].sort(),
              },
              { workspace: scope.workspace },
            );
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
          Version {record.version} of the qualification, verdict {record.verdict === "PASS" ? "pass" : "fail"},{" "}
          {record.checks.length} checks stated, built by {record.implementer.principal_id}. Sandbox only; it does not
          certify production.
        </p>
        {record.limitations.length > 0 ? (
          <>
            <p>Known limitations of this record:</p>
            <ul>
              {record.limitations.map((text) => (
                <li key={text} className="user-text">
                  {text}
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
        <label>
          <input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} /> I reviewed this
          record and I certify it
        </label>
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
