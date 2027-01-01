// SCR-02 Describe: open a scenario from the problem statement, then add synthetic documents.
import { useCallback, useState, type FormEvent } from "react";
import { Link, useLocation, useNavigate } from "react-router";
import { useSession } from "../../auth/session";
import { Button } from "../../components/Button";
import { Field } from "../../components/Field";
import { StatusChip, type Tone } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { stepPath } from "../../shell/steps";
import { useDraft } from "../shared/drafts";
import { ActionFeedback, NeedsWorkspace, Load, VersionLine } from "../shared/parts";
import { useAction, useLatest } from "../shared/hooks";
import { readLatest } from "../shared/reads";
import { useScenario } from "../shared/scenario";
import type { IntakeManifest, Problem } from "../shared/types";

const CLASSIFICATIONS = ["PUBLIC", "INTERNAL", "CONFIDENTIAL", "RESTRICTED"] as const;
const EXAMPLES = [
  "Supplier invoices arrive by e-mail. Each must be matched with its order and delivery note; differences go to a person.",
  "Customer complaints arrive as text. Each must be sorted by topic and answered with a draft that a person approves.",
];

const EMPTY = {
  scenarioId: "",
  workItemId: "",
  problem: "",
  objective: "",
  domain: "",
  language: "en",
  classification: "INTERNAL" as (typeof CLASSIFICATIONS)[number],
  constraints: "",
  goals: "",
};

const lines = (text: string) =>
  text
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);

export function OpenScenarioForm({ fixedId, onOpened }: { fixedId?: string; onOpened?: () => void }) {
  const { client, workspace } = useSession();
  const navigate = useNavigate();
  const [draft, setDraft, clearDraft, dirty] = useDraft(`open:${fixedId ?? ""}`, EMPTY);
  const action = useAction();
  const scenarioId = fixedId ?? draft.scenarioId.trim();
  const set = (patch: Partial<typeof EMPTY>) => setDraft({ ...draft, ...patch });
  const complete = Boolean(
    scenarioId && draft.workItemId.trim() && draft.problem.trim() && draft.objective.trim() && draft.domain.trim(),
  );

  function submit(event: FormEvent) {
    event.preventDefault();
    if (!complete) {
      return;
    }
    action.run(async () => {
      await client.call(
        "open_scenario",
        {
          workspace_id: workspace,
          scenario_id: scenarioId,
          work_item_id: draft.workItemId.trim(),
          problem_text_untrusted: draft.problem,
          business_objective: draft.objective,
          domain: draft.domain,
          language: draft.language,
          data_classification: draft.classification,
          constraints: lines(draft.constraints),
          stakeholders: [],
          success_criteria: lines(draft.goals).map((statement, index) => ({
            criterion_id: `SC-${String(index + 1).padStart(3, "0")}`,
            statement,
          })),
        },
        { workspace },
      );
      clearDraft();
      onOpened?.();
      if (!fixedId) {
        // This form leaves the screen now, so the next one says that it worked.
        navigate(stepPath(scenarioId, "describe"), { state: { opened: true } });
      }
      return "The scenario was opened.";
    });
  }

  // The description is stored once; text written while it is being stored would belong to nothing.
  const text = (name: keyof typeof EMPTY, label: string, hint?: string) => (
    <Field label={label} {...(hint ? { hint } : {})}>
      {(control) => (
        <input
          {...control}
          type="text"
          value={draft[name]}
          readOnly={action.busy}
          onChange={(event) => set({ [name]: event.target.value })}
        />
      )}
    </Field>
  );
  const area = (name: keyof typeof EMPTY, label: string, hint: string) => (
    <Field label={label} hint={hint}>
      {(control) => (
        <textarea
          {...control}
          rows={4}
          value={draft[name]}
          readOnly={action.busy}
          onChange={(event) => set({ [name]: event.target.value })}
        />
      )}
    </Field>
  );

  return (
    <form onSubmit={submit} noValidate>
      <p>
        <strong>Use no real customer data.</strong> This is a sandbox: describe the problem with invented names and
        figures.
      </p>
      <details>
        <summary>Example descriptions</summary>
        <ul>
          {EXAMPLES.map((example) => (
            <li key={example}>{example}</li>
          ))}
        </ul>
      </details>
      {fixedId ? null : text("scenarioId", "Scenario ID", "A short name without spaces or colons.")}
      {area("problem", "The business problem", "In your own words.")}
      {text("objective", "What should be achieved")}
      {area("goals", "Measurable goals (optional)", "One per line. The interview asks how each is measured.")}
      {area("constraints", "Constraints (optional)", "One per line.")}
      {text("domain", "Business area", "For example: finance.")}
      {text("language", "Language of the description")}
      <Field label="Data classification">
        {(control) => (
          <select
            {...control}
            value={draft.classification}
            disabled={action.busy}
            onChange={(event) => set({ classification: event.target.value as typeof draft.classification })}
          >
            {CLASSIFICATIONS.map((item) => (
              <option key={item} value={item}>
                {item.toLowerCase()}
              </option>
            ))}
          </select>
        )}
      </Field>
      {text("workItemId", "Work item ID", "The platform record that the scenario belongs to. Without spaces.")}
      {dirty ? (
        <p className="muted">
          Not saved yet. It stays while you move between screens; reloading the page or signing out loses it.
        </p>
      ) : null}
      <Button
        type="submit"
        disabledReason={
          !workspace
            ? "Sign in with a workspace ID."
            : complete
              ? undefined
              : "Fill the ID, problem, objective, business area and work item ID."
        }
      >
        Open the scenario
      </Button>
      <ActionFeedback banner action={action} />
    </form>
  );
}

export function NewScenario() {
  return (
    <section className="panel">
      <h1>New scenario</h1>
      <OpenScenarioForm />
    </section>
  );
}

const SCAN: Record<string, { tone: Tone; label: string }> = {
  PENDING: { tone: "info", label: "Scan pending" },
  SCAN_PASS: { tone: "ok", label: "Scan passed" },
  SCAN_FAIL: { tone: "danger", label: "Scan failed" },
  QUARANTINED: { tone: "warning", label: "Held in quarantine, not used" },
};

async function base64(file: File): Promise<string> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  for (const byte of bytes) {
    binary += String.fromCharCode(byte);
  }
  return btoa(binary);
}

const KINDS = ["TEXT", "PDF", "CSV", "JSON", "API_SAMPLE", "SYNTHETIC_FIXTURE", "OTHER"];
const USES = [
  ["DISCOVERY_ONLY", "Only to understand the problem"],
  ["FIXTURE_ONLY", "Only as test data"],
  ["READ_ONLY_SNAPSHOT", "As a read-only copy"],
] as const;

function Uploads({ onStored }: { onStored: () => void }) {
  const { door, scenarioId } = useScenario();
  const [file, setFile] = useState<File>();
  const [batch, setBatch] = useDraft(`batch:${scenarioId}`, "", { unsaved: false });
  const [kind, setKind] = useState("TEXT");
  const [use, setUse] = useState<string>("DISCOVERY_ONLY");
  const [synthetic, setSynthetic] = useState(false);
  const [manifest, setManifest] = useDraft<IntakeManifest | null>(`manifest:${scenarioId}`, null, { unsaved: false });
  const action = useAction();
  const reason = !file
    ? "Choose a file."
    : !batch.trim()
      ? "Enter an upload batch ID."
      : synthetic
        ? undefined
        : "Confirm that the document is invented. Real documents are not accepted here.";

  function upload(event: FormEvent) {
    event.preventDefault();
    if (reason || !file) {
      return;
    }
    action.run(async () => {
      const { record } = await door.client.call(
        "intake_sources",
        {
          workspace_id: door.workspace,
          scenario_id: scenarioId,
          mission_id: batch.trim(),
          sources: [
            {
              source_id: file.name.replace(/[^A-Za-z0-9._-]/g, "-").replace(/^[^A-Za-z0-9]+/, "") || "document",
              source_kind: kind,
              origin: file.name,
              data_classification: "SYNTHETIC_LAB",
              allowed_use_scope: use,
              content_base64: await base64(file),
              retention_policy_ref: null,
            },
          ],
        },
        { workspace: door.workspace },
      );
      setManifest(record);
      setSynthetic(false);
      onStored();
      return "The document was received. Its state is in the table below.";
    });
  }

  return (
    <form onSubmit={upload} noValidate>
      <h2>Documents</h2>
      <p>
        Only synthetic (invented) documents. The service scans each upload; a document that has not passed the scan stays
        in quarantine, and Studio has no way around it.
      </p>
      <Field label="Document file">
        {(control) => <input {...control} type="file" onChange={(event) => setFile(event.target.files?.[0])} />}
      </Field>
      <Field label="Upload batch ID" hint="Groups the documents sent together. Without spaces.">
        {(control) => <input {...control} type="text" value={batch} onChange={(event) => setBatch(event.target.value)} />}
      </Field>
      <Field label="Kind of document">
        {(control) => (
          <select {...control} value={kind} onChange={(event) => setKind(event.target.value)}>
            {KINDS.map((item) => (
              <option key={item}>{item}</option>
            ))}
          </select>
        )}
      </Field>
      <Field label="Allowed use">
        {(control) => (
          <select {...control} value={use} onChange={(event) => setUse(event.target.value)}>
            {USES.map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        )}
      </Field>
      <label className="check">
        <input type="checkbox" checked={synthetic} onChange={(event) => setSynthetic(event.target.checked)} />
        This document is synthetic: it holds no real customer data.
      </label>
      <Button type="submit" disabledReason={reason}>
        Upload
      </Button>
      <ActionFeedback banner action={action} />
      {manifest ? (
        <Table
          caption="Last upload, as the service reported it"
          rows={manifest.sources}
          rowKey={(row) => row.source_id}
          emptyText="The batch has no document."
          columns={[
            { header: "Document", cell: (row) => row.origin },
            {
              header: "State",
              cell: (row) => <StatusChip {...(SCAN[row.validation_status] ?? { tone: "neutral", label: row.validation_status })} />,
            },
          ]}
        />
      ) : (
        <p className="muted">
          The service has no read operation for earlier uploads, so their scan state is not available here.
        </p>
      )}
    </form>
  );
}

export function Describe() {
  const scenario = useScenario();
  const { door, scenarioId, data, reload } = scenario;
  const location = useLocation();
  const [openedHere, setOpenedHere] = useState(false);
  const opened = openedHere || (location.state as { opened?: boolean } | null)?.opened === true;
  const artifacts = data?.artifacts;
  const load = useCallback(
    () => readLatest<Problem>(door, scenarioId, artifacts ?? [], "problem-statement"),
    [door, scenarioId, artifacts],
  );
  const problem = useLatest(artifacts ? load : undefined);

  return (
    <section className="panel">
      <h1>Describe</h1>
      {!door.workspace ? (
        <NeedsWorkspace />
      ) : (
        <Load retry={false} state={scenario} label="the scenario">
          {({ summary }) =>
            summary ? (
              <>
                {opened ? <p role="status">The scenario was opened.</p> : null}
                <Load retry={false} state={problem} label="the description">
                  {(record) =>
                    record ? (
                      <>
                        <h2>The problem as recorded</h2>
                        <p className="user-text">{record.problem_text_untrusted}</p>
                        <h2>Objective</h2>
                        <p className="user-text">{record.business_objective}</p>
                        <VersionLine name="Description" record={record} />
                      </>
                    ) : (
                      <p>The scenario has no recorded description.</p>
                    )
                  }
                </Load>
                <Uploads onStored={reload} />
                <p>
                  <Link to={stepPath(scenarioId, "discover")}>Go to the interview</Link>
                </p>
              </>
            ) : (
              <OpenScenarioForm
                fixedId={scenarioId}
                onOpened={() => {
                  setOpenedHere(true);
                  reload();
                }}
              />
            )
          }
        </Load>
      )}
    </section>
  );
}
