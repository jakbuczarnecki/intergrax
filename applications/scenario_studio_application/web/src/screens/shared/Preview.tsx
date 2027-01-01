// What storing the summary would record, and what is still missing, before anything is stored.
import { useCallback, useState } from "react";
import type { OperationBody } from "../../api/client";
import type { components } from "../../api/schema.gen";
import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { ErrorPanel } from "../../components/ErrorPanel";
import { Fields } from "./record";
import { Notices } from "./Notices";
import { ActionFeedback, Tech, OldContent } from "./parts";
import { useAction, useLatest } from "./hooks";
import type { Door } from "./reads";
import { PreviousRun, RuleGaps } from "./rules";
import { NOT_CONFIRMED_MEANS, Origin, readDiscovery } from "./statements";
import { ENTRY_ID, partName } from "./summaryParts";
import type { Discovery } from "./types";
import { serverText } from "./serverCodes";

type View = components["schemas"]["SpecificationPreviewView"];

interface Input {
  door: Door;
  scenarioId: string;
  slug: string;
  edits: Record<string, unknown> | null;
}

async function readPreview({ door, scenarioId, slug, edits }: Input): Promise<View> {
  const { record } = await door.client.call(
    "preview_specification",
    {
      workspace_id: door.workspace,
      scenario_id: scenarioId,
      scenario_slug: slug,
      edits: edits as OperationBody<"preview_specification">["edits"],
    },
    { workspace: door.workspace },
  );
  return record;
}

function Shown({ view, discovery }: { view: View; discovery: Discovery | null }) {
  const { issues, statements } = view;
  return (
    <section aria-label="Preview, nothing is stored" className="statement-group">
      <h3>Preview: nothing is stored yet</h3>
      {issues.length === 0 && !view.pending_question_id ? (
        <p>The service finds nothing missing in this summary.</p>
      ) : (
        <Banner tone="warning">
          <p>Still missing or wrong:</p>
          <ul>
            {view.pending_question_id ? <li>A question of the interview is still open.</li> : null}
            {issues.map((issue) => (
              <li key={`${issue.pointer} ${issue.code}`} className="user-text">
                {serverText(issue.message)} <span className="muted">(at {issue.pointer || "the whole summary"})</span>
              </li>
            ))}
          </ul>
        </Banner>
      )}
      <Notices notices={view.notices} />
      <PreviousRun run={view.previous_run} />
      {view.rule_checks ? (
        <RuleGaps
          checks={view.rule_checks}
          hasDesign={view.rule_checks.some((item) => item.binding_id !== null)}
          hasPlan={view.rule_checks.some((item) => item.test_ids.length > 0)}
        />
      ) : null}
      {statements ? (
        <>
          <p className="muted">{NOT_CONFIRMED_MEANS}</p>
          {Object.keys(ENTRY_ID).map((list) => (
            <div key={list}>
              <h4>{partName(list)}</h4>
              <ul>
                {statements
                  .filter((item) => item.list_name === list)
                  .map((item) => (
                    <li key={item.entry_id}>
                      <span className="user-text">{item.text}</span> <Origin statement={item} discovery={discovery} />
                    </li>
                  ))}
              </ul>
            </div>
          ))}
        </>
      ) : (
        <p>The statements cannot be listed one by one until the points above are put right.</p>
      )}
      <Tech>
        <Fields value={view.document} />
      </Tech>
    </section>
  );
}

export function Preview({ door, scenarioId, slug, edits }: Input) {
  const [seen, setSeen] = useState<{ of: string; view: View; discovery: Discovery | null }>();
  const action = useAction();
  const of = JSON.stringify([slug, edits]);
  return (
    <div>
      <Button
        disabledReason={!slug ? "Enter a short technical name." : undefined}
        onClick={() =>
          action.run(async () => {
            setSeen(undefined);
            const view = await readPreview({ door, scenarioId, slug, edits });
            setSeen({ of, view, discovery: await readDiscovery(door, scenarioId, view.discovery_record_ref) });
            return "The preview is shown below. Nothing was stored.";
          })
        }
      >
        Preview before saving
      </Button>
      <ActionFeedback banner action={action} />
      {seen && seen.of === of ? <Shown view={seen.view} discovery={seen.discovery} /> : null}
      {seen && seen.of !== of ? <p className="muted">Your input changed after the preview. Preview it again.</p> : null}
    </div>
  );
}

/** The failures of the last run, beside the place where the next version is written. */
export function KnownFailures({ door, scenarioId, slug, edits }: Input) {
  const { client, workspace } = door;
  const stored = JSON.stringify(edits);
  const load = useCallback(
    () =>
      readPreview({
        door: { client, workspace },
        scenarioId,
        slug,
        edits: JSON.parse(stored) as Input["edits"],
      }),
    [client, workspace, scenarioId, slug, stored],
  );
  const view = useLatest(load);
  return (
    <>
      {view.error ? (
        <>
          <p>The failures of the last run could not be read.</p>
          <ErrorPanel error={view.error} />
          <Button onClick={view.reload}>Try again</Button>
        </>
      ) : null}
      {view.data ? (
        <>
          {view.stale ? <OldContent label="the failures of the last run" error={view.error} /> : null}
          <PreviousRun run={view.data.previous_run} />
        </>
      ) : null}
    </>
  );
}
