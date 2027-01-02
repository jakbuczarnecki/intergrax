// Reads and changes of the model configuration. Every rule is the service's; this only sends and reports.
import { useSession } from "../../auth/session";
import type { Schemas } from "../shared/api";
import { useAction, useLoad } from "../shared/hooks";
import { useModelWords, type Connection, type Purpose } from "./words";

type Command = Schemas["ModelConfigureCommand"];
type Part = Partial<Pick<Command, "connection" | "connection_id" | "purpose" | "choices">>;

export function useModels() {
  const { client, workspace } = useSession();
  const configuration = useLoad(`models ${workspace}`, async () => {
    const { record } = await client.call("model_configuration", { workspace_id: workspace }, { workspace });
    return record;
  });
  const action = useAction();
  const { texts, CAUSE } = useModelWords();
  const t = texts.done;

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
      change("SET_CONNECTION", { connection }, t.stored(connection.connection_id), stored),
    remove: (connectionId: string) =>
      change("REMOVE_CONNECTION", { connection_id: connectionId }, t.removed(connectionId)),
    assign: (purpose: Purpose, choices: Schemas["ModelChoice"][], stored: () => void) =>
      change("ASSIGN", { purpose, choices }, t.assigned, stored),
    unassign: (purpose: Purpose) => change("UNASSIGN", { purpose }, t.unassigned),
    test: (connectionId: string, model: string) =>
      action.run(async () => {
        const { record } = await client.call(
          "model_test",
          { workspace_id: workspace, connection_id: connectionId, model },
          { workspace },
        );
        return record.passed
          ? t.answered(model)
          : { blocked: t.failed(model, CAUSE[record.cause ?? "UNKNOWN"]) };
      }),
  };
}

export type Models = ReturnType<typeof useModels>;
