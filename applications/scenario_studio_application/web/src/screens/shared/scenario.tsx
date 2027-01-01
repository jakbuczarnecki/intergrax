// The one source of a scenario's state on every screen: the server's lifecycle summary (UXF-R0-18).
import { createContext, useCallback, useContext, useMemo, type ReactNode } from "react";
import { useSession } from "../../auth/session";
import { findScenario, listArtifacts, type Door } from "./reads";
import type { ArtifactSummary, ScenarioSummary } from "./types";
import { useLatest, type Loaded } from "./hooks";

export interface ScenarioData {
  /** `null`: the workspace has no scenario of this ID. */
  summary: ScenarioSummary | null;
  artifacts: ArtifactSummary[];
}

export interface Scenario extends Loaded<ScenarioData> {
  scenarioId: string;
  door: Door;
}

const ScenarioContext = createContext<Scenario | null>(null);

export function ScenarioProvider({ scenarioId, children }: { scenarioId: string; children: ReactNode }) {
  const { client, workspace } = useSession();
  const door = useMemo(() => ({ client, workspace }), [client, workspace]);
  const load = useCallback(async (): Promise<ScenarioData> => {
    const summary = await findScenario(door, scenarioId);
    return { summary, artifacts: summary ? await listArtifacts(door, scenarioId) : [] };
  }, [door, scenarioId]);
  const loaded = useLatest(workspace ? load : undefined);
  return <ScenarioContext.Provider value={{ ...loaded, scenarioId, door }}>{children}</ScenarioContext.Provider>;
}

/** For parts that are also rendered alone, without a scenario around them. */
export const useScenarioIfAny = () => useContext(ScenarioContext);

export function useScenario(): Scenario {
  const scenario = useContext(ScenarioContext);
  if (!scenario) {
    throw new Error("useScenario needs a ScenarioProvider");
  }
  return scenario;
}
