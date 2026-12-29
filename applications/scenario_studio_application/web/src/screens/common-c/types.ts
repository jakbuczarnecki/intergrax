import type { components } from "../../api/schema.gen";

type Schemas = components["schemas"];

export type ScenarioSummary = Schemas["ScenarioSummary"];
export type ArtifactSummary = Schemas["ArtifactSummary"];
export type ArtifactRef = Schemas["ArtifactVersionRef"];
export type Problem = Schemas["BusinessProblemStatement"];
export type Discovery = Schemas["DiscoveryRecord"];
export type Specification = Schemas["BusinessScenarioSpecification"];
export type Blueprint = Schemas["ScenarioBlueprint"];
export type Resolution = Schemas["CapabilityResolutionReport"];
export type IntegrationPlan = Schemas["IntegrationSetupPlan"];
export type IntegrationSetup = Schemas["IntegrationSetup"];
export type SessionState = Schemas["SfxSessionState"];
export type IntakeManifest = Schemas["SourceIntakeManifest"];
export type Principal = Schemas["PrincipalRef"];
