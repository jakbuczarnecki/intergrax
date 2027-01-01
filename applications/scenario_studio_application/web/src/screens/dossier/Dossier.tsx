// SCR-15: qualification records, the admission dossier and its export.

import { useState } from "react";
import { Button } from "../../components/Button";
import { Digest } from "../../components/Digest";
import { EmptyState } from "../../components/states";
import { StatusChip } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { latestOfKind, lifecycleHead, listArtifacts, type Schemas, type Scope, type VersionRef } from "../shared/api";
import { useAction, useLoad, useScope } from "../shared/hooks";
import { ActionFeedback, Code, Load, RefLine, ScreenFrame } from "../shared/parts";
import { EvidenceLinks, OpenRecord } from "../shared/record";
import { RunChooser, useRunIds, type RunIds } from "../shared/runIds";
import { makeRunReport } from "../shared/runReport";
import { Certify, RecordQualification } from "./Qualify";
import { checkStatusWords, kindWords, words } from "../shared/words";
import { missingReason, partWords, limitationText } from "../shared/serverCodes";
import { Export } from "./ExportDossier";
import { versionRef } from "../shared/authoring";
import { type Admission, type Qualification } from "./records";



type Missing = Schemas["MissingPart"];

async function readDossier(scope: Scope) {
  const artifacts = await listArtifacts(scope);
  const qualifications = await latestOfKind<Qualification>(scope, artifacts, "qualification");
  const [dossier] = await latestOfKind<Admission>(scope, artifacts, "admission-dossier");
  const head = await lifecycleHead(scope, artifacts);
  return { qualifications, dossier, state: head?.to };
}

async function assemble(scope: Scope, ids: RunIds, complete: boolean): Promise<Missing[] | { blocked: string }> {
  const artifacts = await listArtifacts(scope);
  const head = await lifecycleHead(scope, artifacts);
  if (!head) {
    return { blocked: "The scenario has no history record." };
  }
  const qualifications = await latestOfKind<Qualification>(scope, artifacts, "qualification");
  const [plan] = await latestOfKind<Schemas["IntegrationSetupPlan"]>(scope, artifacts, "integration-plan");
  let reports: VersionRef[] = [];
  if (complete) {
    const run = await makeRunReport(scope, ids);
    if ("blocked" in run) {
      return run;
    }
    reports = [run.ref];
  }
  const request = {
    schema_version: "sfx.dossier_request.v1" as const,
    workspace_id: scope.workspace,
    scenario_id: scope.scenarioId,
    mission_id: complete ? ids.missionId.trim() : null,
    candidate_id: complete ? ids.candidateId.trim() : null,
    run_id: complete ? ids.runId.trim() : null,
    engineering_job_ref: head.engineering_job_ref,
    integration_plan_ref: plan ? versionRef(plan) : null,
    qualification_record_refs: qualifications.map(versionRef),
    report_refs: reports,
    adversarial_result_refs: [],
  };
  const { record } = await scope.client.call("dossier_assemble", request, { workspace: scope.workspace });
  return record.missing;
}

function DossierView({ scope, dossier }: { scope: Scope; dossier: Admission }) {
  return (
    <div>
      <p>
        Dossier version {dossier.version} <Digest value={dossier.canonical_digest} />. Sandbox only; it is not an
        admission.
      </p>
      <h3>What was built</h3>
      <ul>
        <li>
          Package <code>{dossier.package.package_id}</code> version {dossier.package.package_version}, checksum{" "}
          <Digest value={dossier.package.package_checksum} />
        </li>
        <li>
          Evidence of the build:{" "}
          {dossier.engineering_evidence_bundle_digest ? (
            <Digest value={dossier.engineering_evidence_bundle_digest} />
          ) : (
            "not recorded"
          )}
        </li>
        <li>Who decides on an admission: {dossier.admission_owner_ref ?? "not recorded"}</li>
      </ul>
      <h3>Qualification records in the dossier</h3>
      {dossier.qualification_record_refs.length === 0 ? (
        <p>The dossier lists none.</p>
      ) : (
        <ul>
          {dossier.qualification_record_refs.map((item) => (
            <li key={`${item.artifact_id}:${item.version}`}>
              <OpenRecord scenarioId={scope.scenarioId} target={item} name={`Open qualification record version ${item.version}`} />{" "}
              <RefLine reference={item} />
            </li>
          ))}
        </ul>
      )}
      <h3>Contents</h3>
      <ul>
        {dossier.canonical_artifacts.map((item) => (
          <li key={`${item.artifact_id}:${item.version}`}>
            <OpenRecord
              scenarioId={scope.scenarioId}
              target={item}
              name={`Open ${kindWords(item.artifact_id.split(":")[2] ?? "record")} version ${item.version}`}
            />{" "}
            <RefLine reference={item} />
          </li>
        ))}
      </ul>
      <h3>Security checks</h3>
      <Table
        caption="Security checks in the dossier"
        rows={dossier.security_gate_results}
        rowKey={(row) => row.gate_id}
        emptyText="The dossier lists none."
        columns={[
          { header: "Check", cell: (row) => <Code value={row.gate_id} /> },
          { header: "Result", cell: (row) => <Code value={row.status} /> },
          {
            header: "Evidence",
            cell: (row) => <EvidenceLinks scenarioId={scope.scenarioId} of={words(row.gate_id)} refs={[row.evidence_ref]} />,
          },
        ]}
      />
      <h3>Known limitations</h3>
      <ul>
        {dossier.known_limitations.map((text) => (
          <li key={text}>{limitationText(text)}</li>
        ))}
      </ul>
      <h3>Still needed before production</h3>
      <ul>
        {dossier.required_integrations_for_prod_q.map((item) => (
          <li key={item.integration_id}>
            {item.integration_id} ({words(item.kind)})
          </li>
        ))}
      </ul>
      <Export scope={scope} dossier={dossier} />
    </div>
  );
}

export function Dossier({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const data = useLoad(`dossier ${scope.workspace} ${scenarioId}`, () => readDossier(scope));
  const { ids, setIds, complete, missing: noRun } = useRunIds(scenarioId);
  const [missing, setMissing] = useState<Missing[]>();
  const action = useAction();
  return (
    <ScreenFrame title="Qualification and dossier" scenarioId={scenarioId}>
      <Load state={data} label="qualification records">
        {({ qualifications, dossier, state }) => (
          <>
            <h2>Qualification</h2>
            {qualifications.length === 0 ? (
              <EmptyState title="No qualification record">
                <p>The scenario is not certified.</p>
              </EmptyState>
            ) : (
              qualifications.map((item) => (
                <article key={item.artifact_id}>
                  <p>
                    <StatusChip
                      tone={item.verdict === "PASS" ? "ok" : "danger"}
                      label={`${words(item.qualification_level)}: ${words(item.verdict)}`}
                    />{" "}
                    Sandbox only; it does not certify production.
                  </p>
                  <p>
                    Built by {item.implementer.principal_id}. Independently checked by{" "}
                    {item.verifier ? item.verifier.principal_id : "nobody"}.
                  </p>
                  <Table
                    caption="Checks"
                    rows={item.checks}
                    rowKey={(row) => row.check_id}
                    emptyText="No check recorded."
                    columns={[
                      { header: "Check", cell: (row) => <Code value={row.check_id} /> },
                      { header: "Result", cell: (row) => <Code value={row.status} text={checkStatusWords(row.status)} /> },
                      {
                        header: "Evidence",
                        cell: (row) => (
                          <EvidenceLinks
                            scenarioId={scenarioId}
                            of={words(row.check_id)}
                            refs={row.evidence_ref ? [row.evidence_ref] : []}
                          />
                        ),
                      },
                    ]}
                  />
                  {item.qualification_level === "SANDBOX_TESTED" && item.verdict === "PASS" && state === "SANDBOX_TESTED" ? (
                    <Certify scope={scope} record={item} onCertified={data.reload} />
                  ) : null}
                </article>
              ))
            )}
            <h2>Which run</h2>
            <RunChooser scenarioId={scenarioId} ids={ids} onChange={setIds} />
            <RecordQualification
              scope={scope}
              ids={ids}
              missing={noRun}
              state={state}
              onRecorded={data.reload}
            />
            <h2>Admission dossier</h2>
            {dossier ? <DossierView scope={scope} dossier={dossier} /> : <p>No dossier is assembled.</p>}
            <h2>Assemble the dossier</h2>
            <p>The run chosen above is used. It is optional here: without one the server says what is missing.</p>
            <Button
              authority="L1"
              onClick={() =>
                action.run(async () => {
                  setMissing(undefined);
                  const found = await assemble(scope, ids, complete);
                  if ("blocked" in found) {
                    return found;
                  }
                  setMissing(found);
                  if (found.length === 0) {
                    data.reload();
                    return "The dossier is assembled.";
                  }
                  return "No dossier was assembled. The missing parts are listed below.";
                })
              }
            >
              Assemble
            </Button>
            <ActionFeedback action={action} />
            {missing && missing.length > 0 ? (
              <Table
                caption="Missing parts"
                rows={missing}
                rowKey={(row) => `${row.part}:${row.reason}`}
                emptyText="Nothing is missing."
                columns={[
                  { header: "Part", cell: (row) => partWords(row.part) },
                  { header: "Why", cell: (row) => missingReason(row.reason) },
                ]}
              />
            ) : null}
          </>
        )}
      </Load>
    </ScreenFrame>
  );
}
