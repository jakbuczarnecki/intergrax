// The lifecycle steps and views of package D (Build to Improve, dossier, timeline).
import type { ComponentType } from "react";
import { useParams } from "react-router";
import type { StepSlug } from "../shell/steps";
import { Build } from "./build-job/Build";
import { Dossier } from "./dossier/Dossier";
import { Improve } from "./improve/Improve";
import { Present } from "./present/Present";
import { Run } from "./run/Run";
import { Test } from "./test/Test";
import { Timeline } from "./timeline/Timeline";

export const STEP_SCREENS_D: Partial<Record<StepSlug, ComponentType<{ scenarioId: string }>>> = {
  build: Build,
  test: Test,
  run: Run,
  present: Present,
  improve: Improve,
};

/** Remounted per scenario, so no result of one scenario is shown on another. */
function Scenario({ view: View }: { view: ComponentType<{ scenarioId: string }> }) {
  const { scenarioId = "" } = useParams();
  return <View key={scenarioId} scenarioId={scenarioId} />;
}

export const DossierRoute = () => <Scenario view={Dossier} />;
export const TimelineRoute = () => <Scenario view={Timeline} />;
