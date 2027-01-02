// Reads and changes of the proposal package of one scenario.
import { useState } from "react";
import { SfxError } from "../../api/errors";
import { useSession } from "../../auth/session";
import type { Schemas } from "../shared/api";
import { useDraft } from "../shared/drafts";
import { useAction, useLoad } from "../shared/hooks";
import { readPortfolio } from "../shared/portfolio";

export type Package = Schemas["ProposalPackage"];
export type Approval = Schemas["ProposalApprovalRef"];
export type Exported = Schemas["ProposalExportView"];

export function useProposal(scenarioId: string) {
  const { client, workspace } = useSession();
  const target = { workspace_id: workspace, scenario_id: scenarioId };
  // The approval the service recorded for the package just read, so that a reload still shows it.
  const [recorded, setRecorded] = useState<Approval | null>(null);
  // `null`: nothing was composed yet, which is a state of the screen and not a failure.
  const current = useLoad(`proposal ${workspace} ${scenarioId}`, async (): Promise<Package | null> => {
    try {
      const { record } = await client.call("read_proposal", target, { workspace });
      setRecorded(record.approval);
      return record.package;
    } catch (error) {
      if (error instanceof SfxError && error.code === "sfx.persistence.not_found") {
        return null;
      }
      throw error;
    }
  });
  const runs = useLoad(`proposal-runs:${workspace} ${scenarioId}`, async () => {
    const { entries } = await readPortfolio(client, workspace);
    const found = entries.flatMap((entry) => entry.findings.filter((item) => item.scenario_id === scenarioId));
    return [...new Set(found.map((item) => item.run_id))].sort();
  });
  // The one just given is shown without reading the package again.
  const [held, setHeld] = useDraft<Approval | null>(`proposal-approval:${scenarioId}`, null, { unsaved: false });
  const [exported, setExported] = useState<Exported>();
  const action = useAction();

  return {
    current,
    runs,
    action,
    exported,
    approvalOf: (item: Package) =>
      [held, recorded].find((approval) => approval?.approved_artifact_digest === item.canonical_digest) ?? null,
    compose: (workItemId: string, runId: string | null, done: (version: number) => string) =>
      action.run(async () => {
        const { record } = await client.call(
          "compose_proposal",
          { ...target, work_item_id: workItemId, run_id: runId },
          { workspace },
        );
        setExported(undefined);
        current.reload();
        return done(record.version);
      }),
    approve: async (digest: string, reason: string) => {
      const { record } = await client.call(
        "approve_proposal",
        { ...target, reviewed_digest: digest, reason },
        { workspace },
      );
      setHeld(record);
    },
    exportApproved: (approval: Approval, done: string) =>
      action.run(async () => {
        const { record } = await client.call("export_proposal", { ...target, approval }, { workspace });
        setExported(record);
        return done;
      }),
  };
}

export type Proposals = ReturnType<typeof useProposal>;
