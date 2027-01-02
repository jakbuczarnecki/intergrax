// Reads the proposals and records a person's choice. The service orders them; this only sends and reports.
import { useState } from "react";
import type { SfxClient } from "../../api/client";
import { useSession } from "../../auth/session";
import { nextStepTexts } from "../../language/catalog/screens/nextStep";
import { opportunityTexts } from "../../language/catalog/screens/opportunities";
import { useTexts } from "../../language/context";
import type { Schemas } from "../shared/api";
import { useAction, useLoad } from "../shared/hooks";
import type { Opening } from "../shared/OpenScenarioForm";
import { orReload } from "../shared/reads";
import { ScreenError } from "../shared/screenError";

export type Candidate = Schemas["NextStepCandidate"];
export type Proposal = Omit<Schemas["NextStepPageView"], "next_after_rank" | "schema_version">;

async function readProposals(client: SfxClient, workspace: string): Promise<Proposal> {
  const call = (after: number | null) =>
    client.call("list_next_steps", { workspace_id: workspace, after_rank: after, limit: 50 }, { workspace });
  let { record } = await call(null);
  const proposal = { ...record, candidates: [...record.candidates] };
  while (record.next_after_rank !== null) {
    ({ record } = await call(record.next_after_rank));
    if (record.proposal_digest !== proposal.proposal_digest) {
      throw new ScreenError("client.stale_version", (language) => nextStepTexts[language].changedWhileRead, 409);
    }
    proposal.candidates.push(...record.candidates);
  }
  return proposal;
}

export function useNextStep() {
  const { client, workspace } = useSession();
  const t = useTexts(nextStepTexts);
  const opening = useTexts(opportunityTexts).scenario;
  const proposal = useLoad(`next-steps ${workspace}`, () => readProposals(client, workspace));
  const action = useAction();
  const [opened, setOpened] = useState<string>();
  return {
    proposal,
    action,
    opened,
    choose: (proposalDigest: string, opportunityId: string, reason: string, recorded: () => void) =>
      action.run(() =>
        // The service refuses a choice made on proposals that changed; the screen then reads them again.
        orReload(proposal.reload, async () => {
          await client.call(
            "choose_next_step",
            { workspace_id: workspace, proposal_digest: proposalDigest, opportunity_id: opportunityId, reason },
            { workspace },
          );
          recorded();
          proposal.reload();
          return t.chosen;
        }),
      ),
    open: (order: Opening, done: () => void) =>
      action.run(async () => {
        const { record } = await client.call(
          "open_opportunity_scenario",
          { workspace_id: workspace, ...order },
          { workspace },
        );
        done();
        setOpened(record.scenario_id);
        proposal.reload();
        return opening.done(record.scenario_id);
      }),
  };
}

export type NextStepModel = ReturnType<typeof useNextStep>;
