// Reads and changes of the measurement plan of one scenario.
import { useSession } from "../../auth/session";
import type { Schemas } from "../shared/api";
import { useDraft } from "../shared/drafts";
import { useAction, useLoad } from "../shared/hooks";

export type Terms = Schemas["PlanTerms"];
export type VersionEntry = Schemas["PlanVersionEntry"];
type Approval = Schemas["ScenarioApprovalRef"];

export function useMeasurement(scenarioId: string) {
  const { client, workspace } = useSession();
  const target = { workspace_id: workspace, scenario_id: scenarioId };
  // The service shows the approvals it recorded; those just given are also sent, so both appear at their version.
  const [held, setHeld] = useDraft<Approval[]>(`plan-approvals:${scenarioId}`, [], { unsaved: false });
  const plans = useLoad(
    `plans ${workspace} ${scenarioId}`,
    async () => {
      const entries: VersionEntry[] = [];
      let after: number | null = 0;
      while (after !== null) {
        const { record }: { record: Schemas["MeasurementPlanPageView"] } = await client.call(
          "read_measurement_plans",
          { ...target, approvals: held, after_version: after, limit: 100 },
          { workspace },
        );
        entries.push(...record.entries);
        after = record.next_after_version;
      }
      return entries;
    },
    held.length,
  );
  const action = useAction();

  return {
    plans,
    action,
    propose: (workItemId: string, terms: Terms, done: string, recorded: () => void) =>
      action.run(async () => {
        await client.call("propose_measurement_plan", { ...target, work_item_id: workItemId, terms }, { workspace });
        recorded();
        plans.reload();
        return done;
      }),
    change: (terms: Terms, reason: string, done: (version: number) => string, recorded: () => void) =>
      action.run(async () => {
        const { record } = await client.call("change_measurement_plan", { ...target, terms, reason }, { workspace });
        recorded();
        plans.reload();
        return done(record.version);
      }),
    approve: async (digest: string, reason: string) => {
      const { record } = await client.call(
        "approve_measurement_plan",
        { ...target, reviewed_digest: digest, reason },
        { workspace },
      );
      setHeld([...held, record]);
    },
  };
}

export type Measurements = ReturnType<typeof useMeasurement>;
