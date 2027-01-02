// A person submits the approved design for building. What is sent is shown first.
import { useState } from "react";
import { Link } from "react-router";
import { Button } from "../../components/Button";
import { stepPath } from "../shared/steps";
import { useDraft } from "../shared/drafts";
import { useWords } from "../shared/words";
import { buildJobTexts } from "../../language/catalog/screens/buildJob";
import { useTexts } from "../../language/context";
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
  const t = useTexts(buildJobTexts);
  const { when } = useWords();
  const build =useAction();
  const prepare = useAction();
  const sendDraft = useAction();
  const [draft, setDraft] = useState<Draft>();
  const options = { workspace: scope.workspace };

  return (
    <section aria-label={t.submitRegion}>
      <h2>{t.submitHeading}</h2>
      <p>{t.willBeSent}</p>
      <ul>
        <li>
          {t.designLine(blueprint.version, specification.title, approval.approver.principal_id, when(approval.decided_at))}
        </li>
        <li>
          {t.buildInto} <code>{blueprint.workspace_path}</code>.
        </li>
      </ul>
      <Tech>
        <p>
          {t.design}: <RefLine reference={versionRef(blueprint)} />
        </p>
        <p>
          {t.approval} <code>{approval.binding_id}</code>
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
            return t.submitted;
          })
        }
      >
        {t.submit}
      </Button>
      <ActionFeedback action={build} />

      <h3>{t.assistantHeading}</h3>
      <p>{t.assistantIntro}</p>
      <Button
        authority="L1"
        disabledReason={testPlan ? undefined : t.planFirst}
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
            return t.draftPrepared;
          })
        }
      >
        {t.prepare}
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
                return t.draftSent;
              })
            }
          >
            {t.sendDraft}
          </Button>
          <ActionFeedback action={sendDraft} />
        </>
      ) : null}
    </section>
  );
}

/** Shown while the scenario is at "Design approved": that is when the service accepts a submission. */
export function Submit({ scope, turn, onSubmitted }: { scope: Scope; turn: number; onSubmitted: () => void }) {
  const t = useTexts(buildJobTexts);
  const state = useLoad(
    `submit ${scope.workspace} ${scope.scenarioId}`,
    async () => {
      const head = await lifecycleHead(scope);
      return { state: head?.to, design: head?.to === "APPROVED" ? await readApprovedDesign(scope) : null };
    },
    turn,
  );
  return (
    <Load state={state} label={t.whatCanBeSubmitted}>
      {({ state: reached, design }) => {
        if (design?.approval) {
          return <Form scope={scope} design={design as Approved} onSubmitted={onSubmitted} />;
        }
        return reached === undefined || ["DRAFT", "DISCOVERED", "SPECIFIED", "BLUEPRINTED", "APPROVED"].includes(reached) ? (
          <p>
            {t.personSubmits} <Link to={stepPath(scope.scenarioId, "approve")}>{t.goToApprove}</Link>
          </p>
        ) : null;
      }}
    </Load>
  );
}
