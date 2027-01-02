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
import { useWords } from "../shared/words";
import { useCodes } from "../shared/serverCodes";
import { useLanguage, useTexts } from "../../language/context";
import { dossierScreenTexts } from "../../language/catalog/screens/dossier";
import type { Language } from "../../language/language";
import { Export } from "./ExportDossier";
import { versionRef } from "../shared/authoring";
import { type Admission, type Qualification } from "./records";
import { Limitation } from "../shared/Limitation";
import { ServiceSentence } from "../shared/ServiceSentence";

type Missing = Schemas["MissingPart"];

async function readDossier(scope: Scope) {
  const artifacts = await listArtifacts(scope);
  const qualifications = await latestOfKind<Qualification>(scope, artifacts, "qualification");
  const [dossier] = await latestOfKind<Admission>(scope, artifacts, "admission-dossier");
  const head = await lifecycleHead(scope, artifacts);
  return { qualifications, dossier, state: head?.to };
}

async function assemble(
  scope: Scope,
  ids: RunIds,
  complete: boolean,
  language: Language,
): Promise<Missing[] | { blocked: string }> {
  const artifacts = await listArtifacts(scope);
  const head = await lifecycleHead(scope, artifacts);
  if (!head) {
    return { blocked: dossierScreenTexts[language].noHistory };
  }
  const qualifications = await latestOfKind<Qualification>(scope, artifacts, "qualification");
  const [plan] = await latestOfKind<Schemas["IntegrationSetupPlan"]>(scope, artifacts, "integration-plan");
  let reports: VersionRef[] = [];
  if (complete) {
    const run = await makeRunReport(scope, ids, language);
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
  const t = useTexts(dossierScreenTexts);
  const { words, kindWords } = useWords();
  return (
    <div>
      <p>
        {t.dossierLine(dossier.version)} <Digest value={dossier.canonical_digest} />. {t.notAdmission}
      </p>
      <h3>{t.built}</h3>
      <ul>
        <li>
          {t.package} <code>{dossier.package.package_id}</code> {t.packageVersion(dossier.package.package_version)}{" "}
          <Digest value={dossier.package.package_checksum} />
        </li>
        <li>
          {t.buildEvidence}{" "}
          {dossier.engineering_evidence_bundle_digest ? (
            <Digest value={dossier.engineering_evidence_bundle_digest} />
          ) : (
            t.notRecorded
          )}
        </li>
        <li>{t.admissionOwner(dossier.admission_owner_ref ?? t.notRecorded)}</li>
      </ul>
      <h3>{t.records}</h3>
      {dossier.qualification_record_refs.length === 0 ? (
        <p>{t.noneListed}</p>
      ) : (
        <ul>
          {dossier.qualification_record_refs.map((item) => (
            <li key={`${item.artifact_id}:${item.version}`}>
              <OpenRecord scenarioId={scope.scenarioId} target={item} name={t.openQualification(item.version)} />{" "}
              <RefLine reference={item} />
            </li>
          ))}
        </ul>
      )}
      <h3>{t.contents}</h3>
      <ul>
        {dossier.canonical_artifacts.map((item) => (
          <li key={`${item.artifact_id}:${item.version}`}>
            <OpenRecord
              scenarioId={scope.scenarioId}
              target={item}
              name={t.openArtifact(
                kindWords(item.artifact_id.split(":")[2] ?? t.record),
                item.version,
              )}
            />{" "}
            <RefLine reference={item} />
          </li>
        ))}
      </ul>
      <h3>{t.securityChecks}</h3>
      <Table
        caption={t.securityCaption}
        rows={dossier.security_gate_results}
        rowKey={(row) => row.gate_id}
        emptyText={t.noneListed}
        columns={[
          { header: t.check, cell: (row) => <Code value={row.gate_id} text={words(row.gate_id)} /> },
          { header: t.result, cell: (row) => <Code value={row.status} text={words(row.status)} /> },
          {
            header: t.evidence,
            cell: (row) => <EvidenceLinks scenarioId={scope.scenarioId} of={words(row.gate_id)} refs={[row.evidence_ref]} />,
          },
        ]}
      />
      <h3>{t.limitations}</h3>
      <ul>
        {dossier.known_limitations.map((text) => (
          <li key={text}>
            <Limitation line={text} />
          </li>
        ))}
      </ul>
      <h3>{t.beforeProduction}</h3>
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
  const t = useTexts(dossierScreenTexts);
  const { language } = useLanguage();
  const { words, checkStatusWords } = useWords();
  const { missingReason, partWords } = useCodes();
  const scope = useScope(scenarioId);
  const data = useLoad(`dossier ${scope.workspace} ${scenarioId}`, () => readDossier(scope));
  const { ids, setIds, complete, missing: noRun } = useRunIds(scenarioId);
  const [missing, setMissing] = useState<Missing[]>();
  const action = useAction();
  return (
    <ScreenFrame title={t.title} scenarioId={scenarioId}>
      <Load state={data} label={t.loading}>
        {({ qualifications, dossier, state }) => (
          <>
            <h2>{t.qualification}</h2>
            {qualifications.length === 0 ? (
              <EmptyState title={t.noQualification}>
                <p>{t.notCertified}</p>
              </EmptyState>
            ) : (
              qualifications.map((item) => (
                <article key={item.artifact_id}>
                  <p>
                    <StatusChip
                      tone={item.verdict === "PASS" ? "ok" : "danger"}
                      label={t.level(words(item.qualification_level), words(item.verdict))}
                    />{" "}
                    {t.notProduction}
                  </p>
                  <p>
                    {t.builtBy(item.implementer.principal_id, item.verifier?.principal_id ?? null)}
                  </p>
                  <Table
                    caption={t.checks}
                    rows={item.checks}
                    rowKey={(row) => row.check_id}
                    emptyText={t.noCheck}
                    columns={[
                      { header: t.check, cell: (row) => <Code value={row.check_id} text={words(row.check_id)} /> },
                      { header: t.result, cell: (row) => <Code value={row.status} text={checkStatusWords(row.status)} /> },
                      {
                        header: t.evidence,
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
            <h2>{t.whichRun}</h2>
            <RunChooser scenarioId={scenarioId} ids={ids} onChange={setIds} />
            <RecordQualification
              scope={scope}
              ids={ids}
              missing={noRun}
              state={state}
              onRecorded={data.reload}
            />
            <h2>{t.admissionDossier}</h2>
            {dossier ? <DossierView scope={scope} dossier={dossier} /> : <p>{t.noDossier}</p>}
            <h2>{t.assembleHeading}</h2>
            <p>{t.assembleHint}</p>
            <Button
              authority="L1"
              onClick={() =>
                action.run(async () => {
                  setMissing(undefined);
                  const found = await assemble(scope, ids, complete, language);
                  if ("blocked" in found) {
                    return found;
                  }
                  setMissing(found);
                  if (found.length === 0) {
                    data.reload();
                    return t.assembled;
                  }
                  return t.notAssembled;
                })
              }
            >
              {t.assemble}
            </Button>
            <ActionFeedback action={action} />
            {missing && missing.length > 0 ? (
              <Table
                caption={t.missingParts}
                rows={missing}
                rowKey={(row) => `${row.part}:${row.reason}`}
                emptyText={t.nothingMissing}
                columns={[
                  { header: t.part, cell: (row) => partWords(row.part) },
                  { header: t.why, cell: (row) => <ServiceSentence message={row.reason} source={missingReason(row.reason)} /> },
                ]}
              />
            ) : null}
          </>
        )}
      </Load>
    </ScreenFrame>
  );
}
