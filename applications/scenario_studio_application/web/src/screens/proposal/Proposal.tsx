// The proposal of one scenario: compose it, read it, approve one exact version and export that version.
import { Button } from "../../components/Button";
import { SelectField } from "../../components/SelectField";
import { EmptyState } from "../../components/states";
import { proposalTexts } from "../../language/catalog/screens/proposal";
import { useTexts } from "../../language/context";
import { useDraft } from "../shared/drafts";
import { ActionFeedback, Load, NeedsWorkspace, ScreenFrame } from "../shared/parts";
import { useScenario } from "../shared/scenario";
import { ScreenIntro } from "../shared/ScreenIntro";
import { VersionApproval } from "../shared/VersionApproval";
import { Content } from "./Content";
import { useProposal, type Package, type Proposals } from "./useProposal";

export function Proposal({ scenarioId }: { scenarioId: string }) {
  const t = useTexts(proposalTexts);
  const { door } = useScenario();
  return (
    <ScreenFrame title={t.title} scenarioId={scenarioId}>
      <ScreenIntro question={t.question} next={t.next} />
      {door.workspace ? <Loaded scenarioId={scenarioId} /> : <NeedsWorkspace />}
    </ScreenFrame>
  );
}

function Loaded({ scenarioId }: { scenarioId: string }) {
  const t = useTexts(proposalTexts);
  const model = useProposal(scenarioId);
  const scenario = useScenario();
  return (
    <>
      <ActionFeedback action={model.action} banner />
      <Load state={scenario} label={t.theProposal}>
        {({ summary }) =>
          summary ? (
            <>
              <Compose model={model} workItemId={summary.work_item_id} />
              <Load state={model.current} label={t.theProposal}>
                {(item) => (item ? <Current item={item} model={model} /> : <Nothing />)}
              </Load>
            </>
          ) : (
            <p>{t.unknownScenario}</p>
          )
        }
      </Load>
    </>
  );
}

function Nothing() {
  const t = useTexts(proposalTexts);
  return (
    <EmptyState title={t.emptyTitle}>
      <p>{t.emptyText}</p>
    </EmptyState>
  );
}

function Compose({ model, workItemId }: { model: Proposals; workItemId: string }) {
  const t = useTexts(proposalTexts);
  const [run, setRun] = useDraft(`proposal-run:${workItemId}`, "", { unsaved: false });
  return (
    <section aria-label={t.compose.title}>
      <h2>{t.compose.title}</h2>
      <Load state={model.runs} label={t.theRuns}>
        {(runs) => (
          <>
            <SelectField
              label={t.compose.run}
              value={run}
              options={[["", t.compose.noRun], ...runs.map((id) => [id, id] as const)]}
              onChange={setRun}
            />
            <Button authority="L1" onClick={() => model.compose(workItemId, run || null, t.compose.done)}>
              {t.compose.button}
            </Button>
          </>
        )}
      </Load>
    </section>
  );
}

function Current({ item, model }: { item: Package; model: Proposals }) {
  const t = useTexts(proposalTexts);
  const approval = model.approvalOf(item);
  const files = model.exported?.package.canonical_digest === item.canonical_digest ? model.exported.files : [];
  return (
    <>
      <Content item={item} />
      <h2>{t.approval.title}</h2>
      {approval ? (
        <>
          <p>{t.approval.approved(item.version, approval.approver.principal_id)}</p>
          <p>
            <code className="full-digest">{item.canonical_digest}</code>
          </p>
          <Button authority="L2" onClick={() => model.exportApproved(approval, t.exporting.done)}>
            {t.exporting.button}
          </Button>
          <ul>
            {files.map((file) => (
              <li key={file.name}>
                <a href={`data:text/plain;charset=utf-8,${encodeURIComponent(file.content)}`} download={file.name}>
                  {t.exporting.download(file.name)}
                </a>
              </li>
            ))}
          </ul>
        </>
      ) : (
        <VersionApproval
          version={item.version}
          digest={item.canonical_digest}
          draftKey={item.artifact_id}
          action={model.action}
          approve={async (reason) => {
            await model.approve(item.canonical_digest, reason);
            return t.approval.done(item.version);
          }}
        />
      )}
      <p className="muted">{t.approval.lost}</p>
    </>
  );
}
