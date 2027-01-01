// The status, reason and texts of every step, as the service gives them. Nothing is worked out here.
import { createContext, useCallback, useContext, useEffect, useRef, type ReactNode } from "react";
import { useScenario } from "../screens/shared/scenario";
import { useLatest, type Loaded } from "../screens/shared/hooks";
import type { Schemas } from "../screens/shared/api";
import type { StepSlug } from "../screens/shared/steps";

export type StepList = Schemas["StepListView"];
export type StepView = Schemas["StepView"];

const StepsContext = createContext<Loaded<StepList> | null>(null);

/** Reads the steps again whenever the scenario was read again, and when another step is opened. */
export function StepsProvider({ step, children }: { step: StepSlug; children: ReactNode }) {
  const { data, scenarioId, door } = useScenario();
  const known = Boolean(data?.summary);
  const load = useCallback(async (): Promise<StepList> => {
    const { client, workspace } = door;
    const { record } = await client.call("read_steps", { workspace_id: workspace, scenario_id: scenarioId }, { workspace });
    return record;
  }, [door, scenarioId]);
  const steps = useLatest(known ? load : undefined);
  const { reload } = steps;
  const seen = useRef<unknown>(undefined);
  useEffect(() => {
    // The first read is made by `useLoad`; an action or a new page asks for the next one.
    if (known && seen.current !== undefined) {
      reload();
    }
    seen.current = known ? data : undefined;
  }, [known, data, step, reload]);
  return <StepsContext.Provider value={steps}>{children}</StepsContext.Provider>;
}

export function useSteps(): Loaded<StepList> {
  const steps = useContext(StepsContext);
  if (!steps) {
    throw new Error("useSteps needs a StepsProvider");
  }
  return steps;
}
