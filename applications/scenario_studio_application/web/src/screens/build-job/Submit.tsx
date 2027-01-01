// A person submits the approved design for building. What is sent is shown first.
import { useState } from "react";
import { Link } from "react-router";
import { Button } from "../../components/Button";
import { stepPath } from "../shared/steps";
import { useDraft } from "../shared/drafts";
import { when } from "../shared/words";
import { readApprovedDesign, readCaller, versionRef, type ApprovedDesign } from "../shared/authoring";
import { lifecycleHead, type Schemas, type Scope } from "../shared/api";
import { useAction, useLoad } from "../shared/hooks";
import { ActionFeedback, Load, RefLine, Tech } from "../shared/parts";

type Request = Schemas["EngineeringHandoffRequest"];
type Draft = Schemas["SefIntentDraft"];
type Approved = ApprovedDesign & { approval: Schemas["ApprovalSummary"] };

/**
 * The sealed request. Its digest is the service's (`sfx.canonicalize`), and the request is kept until it is accepted,
 * so a retry after a lost answer sends the same record.
 */
function useRequest(scope: Scope, design: Approved) {
  const [kept, keep, forget] = useDraft<Request | null>(`handoff ${scope.scenarioId}`, null, { unsaved: false });
  async function seal(draft: Draft | null): Promise<Request> {
    const { blueprint, specification, approval } = design;
    const mode: Request["mode"] = draft ? "AGENTIC_ENGINEERING" : "DETERMINISTIC_SCAFFOLD";
    if (kept && kept.approval_ref === approval.binding_id && kept.mode === mode) {
      return kept;
    }
    const unsealed = {
      schema_version: "sfx.engineering_handoff_request.v1",
      tenant_id: blueprint.tenant_id,
      workspace_id: scope.workspace,
      work_item_id: blueprint.work_item_id,
      scenario_id: scope.scenarioId,
      artifact_id: `sfx:${scope.scenarioId}:handoff-${Date.now().toString(36)}`,
      version: 1,
      created_at: new Date().toISOString(),
      created_by: await readCaller(scope, specification),
      blueprint_ref: versionRef(blueprint),
      blueprint_digest: blueprint.canonical_digest,
      approval_ref: approval.binding_id,
      mode,
      workspace_path: blueprint.workspace_path,
      sef_intent_draft: draft,
    };
    const answer = await scope.client.call("canonicalize", unsealed as never, { workspace: scope.workspace });
    const request = { ...unsealed, canonical_digest: answer.canonical_digest } as Request;
    keep(request);
    return request;
  }
  return { seal, forget };
}

function Form({ scope, design, onSubmitted }: { scope: Scope; design: Approved; onSubmitted: () => void }) {
  const { blueprint, specification, approval, testPlan } = design;
  const { seal, forget } = useRequest(scope, design);
  const build = useAction();
  const prepare = useAction();
  const sendDraft = useAction();
  const [draft, setDraft] = useState<Draft>();
  const options = { workspace: scope.workspace };

  return (
    <section aria-label="Submit for building">
      <h2>Submit for building</h2>
      <p>This is what will be sent, in your name:</p>
      <ul>
        <li>
          Design version {blueprint.version} of {specification.title}, approved by {approval.approver.principal_id} on{" "}
          {when(approval.decided_at)}.
        </li>
        <li>
          Build: from templates, into the folder <code>{blueprint.workspace_path}</code>.
        </li>
      </ul>
      <Tech>
        <p>
          Design: <RefLine reference={versionRef(blueprint)} />
        </p>
        <p>
          Approval <code>{approval.binding_id}</code>
        </p>
      </Tech>
      <Button
        authority="L2"
        onClick={() =>
          build.run(async () => {
            const request = await seal(null);
            await scope.client.call("submit_engineering", { workspace_id: scope.workspace, request }, options);
            forget();
            onSubmitted();
            return "Submitted. The build job is listed above.";
          })
        }
      >
        Submit for building
      </Button>
      <ActionFeedback action={build} />

      <h3>Or let an engineering assistant build it</h3>
      <p>
        First Studio prepares the text of the request from the approved records. You read it, then you send it. A host
        without the assistant refuses.
      </p>
      <Button
        authority="L1"
        disabledReason={testPlan ? undefined : "Make the test plan on the Test screen first."}
        onClick={() =>
          prepare.run(async () => {
            const { record } = await scope.client.call(
              "prepare_engineering_draft",
              {
                workspace_id: scope.workspace,
                scenario_id: scope.scenarioId,
                approval_ref: approval.binding_id,
                blueprint_ref: versionRef(blueprint),
                specification_ref: blueprint.specification_ref,
                test_plan_ref: versionRef(testPlan as Schemas["ScenarioTestPlan"]),
              },
              options,
            );
            setDraft(record as unknown as Draft);
            return "Draft prepared. Nothing was sent yet. Read it below.";
          })
        }
      >
        Prepare an engineering draft
      </Button>
      <ActionFeedback action={prepare} />
      {draft ? (
        <>
          <pre className="user-text">{draft.text_untrusted}</pre>
          <Button
            authority="L2"
            onClick={() =>
              sendDraft.run(async () => {
                const request = await seal(draft);
                await scope.client.call(
                  "submit_agentic_handoff",
                  {
                    workspace_id: scope.workspace,
                    request,
                    specification_ref: blueprint.specification_ref,
                    test_plan_ref: versionRef(testPlan as Schemas["ScenarioTestPlan"]),
                  },
                  options,
                );
                forget();
                onSubmitted();
                return "The draft was submitted to the assistant.";
              })
            }
          >
            Submit this draft
          </Button>
          <ActionFeedback action={sendDraft} />
        </>
      ) : null}
    </section>
  );
}

/** Shown while the scenario is at "Design approved": that is when the service accepts a submission. */
export function Submit({ scope, turn, onSubmitted }: { scope: Scope; turn: number; onSubmitted: () => void }) {
  const state = useLoad(
    `submit ${scope.workspace} ${scope.scenarioId}`,
    async () => {
      const head = await lifecycleHead(scope);
      return { state: head?.to, design: head?.to === "APPROVED" ? await readApprovedDesign(scope) : null };
    },
    turn,
  );
  return (
    <Load state={state} label="what can be submitted">
      {({ state: reached, design }) => {
        if (design?.approval) {
          return <Form scope={scope} design={design as Approved} onSubmitted={onSubmitted} />;
        }
        return reached === undefined || ["DRAFT", "DISCOVERED", "SPECIFIED", "BLUEPRINTED", "APPROVED"].includes(reached) ? (
          <p>
            A person submits an approved design for building. <Link to={stepPath(scope.scenarioId, "approve")}>Go to Approve</Link>
          </p>
        ) : null;
      }}
    </Load>
  );
}
