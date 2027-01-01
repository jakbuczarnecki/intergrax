import type { Schemas, VersionRef } from "../shared/api";

export type Admission = Schemas["ScenarioAdmissionDossier"];

export type Qualification = Schemas["ScenarioQualificationRecord"];

export function refOf(record: Qualification | Admission | Schemas["IntegrationSetupPlan"]): VersionRef {
  return {
    schema_id: record.schema_version,
    artifact_id: record.artifact_id,
    version: record.version,
    canonical_digest: record.canonical_digest,
  };
}
