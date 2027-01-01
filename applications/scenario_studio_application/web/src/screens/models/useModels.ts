// Reads and changes of the model configuration. Every rule is the service's; this only sends and reports.
import { useSession } from "../../auth/session";
import type { Schemas } from "../shared/api";
import { useAction, useLoad } from "../shared/hooks";
import { CAUSE, type Connection, type Purpose } from "./words";

type Command = Schemas["ModelConfigureCommand"];
type Part = Partial<Pick<Command, "connection" | "connection_id" | "purpose" | "choices">>;

export function useModels() {
  const { client, workspace } = useSession();
  const configuration = useLoad(`models ${workspace}`, async () => {
    const { record } = await client.call("model_configuration", { workspace_id: workspace }, { workspace });
    return record;
  });
  const action = useAction();

  /** Every change names the version it was made against, so a change made elsewhere is not overwritten. */
  const change = (command: Command["action"], part: Part, done: string, stored?: () => void) =>
    action.run(async () => {
      await client.call(
        "model_configure",
        {
          workspace_id: workspace,
          action: command,
          expected_version: configuration.data?.version ?? configuration.kept?.version ?? 0,
          connection: null,
          connection_id: null,
          purpose: null,
          choices: null,
          ...part,
        },
        { workspace },
      );
      stored?.();
      configuration.reload();
      return done;
    });

  return {
    configuration,
    action,
    store: (connection: Connection, stored: () => void) =>
      change("SET_CONNECTION", { connection }, `The provider ${connection.connection_id} is stored.`, stored),
    remove: (connectionId: string) =>
      change("REMOVE_CONNECTION", { connection_id: connectionId }, `The provider ${connectionId} is removed.`),
    assign: (purpose: Purpose, choices: Schemas["ModelChoice"][], stored: () => void) =>
      change("ASSIGN", { purpose, choices }, "Every chosen model answered a test and is assigned.", stored),
    unassign: (purpose: Purpose) => change("UNASSIGN", { purpose }, "The assignment is removed."),
    test: (connectionId: string, model: string) =>
      action.run(async () => {
        const { record } = await client.call(
          "model_test",
          { workspace_id: workspace, connection_id: connectionId, model },
          { workspace },
        );
        return record.passed
          ? `The model ${model} answered.`
          : { blocked: `The test of ${model} failed. ${CAUSE[record.cause ?? "UNKNOWN"]}` };
      }),
  };
}

export type Models = ReturnType<typeof useModels>;
