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
import { CHECK_IDS, useWords, type CheckId } from "../shared/words";
import { useTexts } from "../../language/context";
import { dossierScreenTexts } from "../../language/catalog/screens/dossier";
import { listRuns, type RunIds } from "../shared/runIds";
import { useCodes } from "../shared/serverCodes";

type Status = Schemas["QualificationCheck"]["status"];
type Qualification = Schemas["ScenarioQualificationRecord"];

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
  const t = useTexts(dossierScreenTexts);
  const { words, checkStatusWords } = useWords();
  const statuses = [
    ["", t.notStated],
    ...(["PASS", "FAIL", "NOT_APPLICABLE", "BLOCKED"] as const).map(
      (status) => [status, checkStatusWords(status)] as const,
    ),
  ] as const;
  const verdicts = [["", t.choose], ...(["PASS", "FAIL"] as const).map((item) => [item, words(item)] as const)] as const;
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
              options={statuses}
              onChange={(status) => set({ ...entry, status: status as Status | "" })}
            />
            {entry.status ? (
              <TextField
                label={t.evidenceFor(words(id))}
                type="text"
                value={entry.evidence}
                onChange={(evidence) => set({ ...entry, evidence })}
              />
            ) : null}
          </div>
        );
      })}
      <SelectField
        label={t.verdict}
        value={verdict}
        options={verdicts}
        onChange={(chosen) => onChange({ ...draft, verdict: chosen as Draft["verdict"] })}
      />
      <TextArea label={t.limitationsField} value={limitations} onChange={(text) => onChange({ ...draft, limitations: text })} />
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
  const t = useTexts(dossierScreenTexts);
  const stated = CHECK_IDS.flatMap((id) => {
    const entry = checks[id];
    return entry?.status ? [{ check_id: id, status: entry.status, evidence_ref: entry.evidence.trim() || null }] : [];
  });
  const failed = stated.some((item) => item.status === "FAIL" || item.status === "BLOCKED");

  return (
    <section aria-label={t.recordHeading}>
      <h2>{t.recordHeading}</h2>
      <p>{t.recordIntro}</p>
      {runId ? <Statement draft={draft} onChange={setDraft} /> : null}
      <Button
        authority="L2"
        disabledReason={
          state !== "SANDBOX_TESTED"
            ? t.notTested
            : (missing ??
              (stated.length === 0
                ? t.stateOne
                : !verdict
                  ? t.chooseVerdict
                  : verdict === "PASS" && failed
                    ? t.passWithFailure
                    : undefined))
        }
        onClick={() =>
          action.run(async () => {
            const run = (await listRuns(scope)).find((item) => item.run_id === runId);
            if (!run?.job_id) {
              return { blocked: t.noJob };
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
            return t.recorded;
          })
        }
      >
        {t.recordButton}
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
  const t = useTexts(dossierScreenTexts);
  const { words } = useWords();
  const { limitationText } = useCodes();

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
      return t.certified;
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
        {t.certify}
      </Button>
      <p className="muted">{t.secondPerson}</p>
      <Dialog open={asking} title={t.certifyTitle} onClose={() => setAsking(false)}>
        <p>
          {t.certifySummary(
            record.version,
            words(record.verdict).toLowerCase(),
            record.checks.length,
            record.implementer.principal_id,
          )}
        </p>
        {record.limitations.length > 0 ? (
          <>
            <p>{t.recordLimitations}</p>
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
            {t.digest} <code>{record.canonical_digest}</code>
          </p>
        </Tech>
        <Checkbox checked={confirmed} onChange={setConfirmed}>
          {" "}
          {t.reviewed}
        </Checkbox>
        <p>
          <Button disabledReason={confirmed ? undefined : t.tickFirst} onClick={certify}>
            {t.certifyVersion(record.version)}
          </Button>
        </p>
      </Dialog>
      <ActionFeedback action={action} />
    </div>
  );
}
