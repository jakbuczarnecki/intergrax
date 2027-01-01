// SCR-08: the versions waiting for a decision, the decisions taken, and one version to decide.
import { useCallback, useMemo } from "react";
import { Link, useParams } from "react-router";
import { useSession } from "../../auth/session";
import { Digest } from "../../components/Digest";
import { ActionFeedback, NeedsWorkspace, Load } from "../shared/parts";
import { useAction, useLatest, type Loaded } from "../shared/hooks";
import { listScenarios, type Door } from "../shared/reads";
import { levelWords, when, who } from "../shared/words";
import { Decide } from "./Decide";
import { PackageView } from "./Package";
import { approvalPath } from "./paths";
import { isOpen, listDesignApprovals, listPending, listRejections, readReviewed, type Reviewed } from "./reads";

function useDoor(): Door {
  const { client, workspace } = useSession();
  return useMemo(() => ({ client, workspace }), [client, workspace]);
}

type TitleOf = (scenarioId: string) => string;

/** The title of a scenario; its ID while the titles are not read, or when they cannot be. */
function useTitles(door: Door): { titles: Loaded<Map<string, string | null>>; titleOf: TitleOf } {
  const load = useCallback(async () => {
    const titles = new Map<string, string | null>();
    let after: string | null = null;
    do {
      const page: Awaited<ReturnType<typeof listScenarios>> = await listScenarios(door, after);
      page.scenarios.forEach((item) => titles.set(item.scenario_id, item.title));
      after = page.next_after_scenario_id;
    } while (after);
    return titles;
  }, [door]);
  const titles = useLatest(door.workspace ? load : undefined);
  const { data } = titles;
  return {
    titles,
    titleOf: (scenarioId) => (data?.has(scenarioId) ? (data.get(scenarioId) ?? "No title yet") : scenarioId),
  };
}

/** Says when the titles on the page are old or could not be read; the IDs stand in for them. */
function TitlesNotice({ titles }: { titles: Loaded<Map<string, string | null>> }) {
  return titles.stale ? (
    <Load state={titles} label="the scenario titles">
      {() => null}
    </Load>
  ) : null;
}

export function Inbox() {
  const door = useDoor();
  const { titles, titleOf } = useTitles(door);
  if (!door.workspace) {
    return <NeedsWorkspace />;
  }
  return (
    <section aria-label="Approval inbox">
      <h1>Approval inbox</h1>
      <p>Sandbox only. Each version is decided on its own, by a person who wrote no part of it.</p>
      <TitlesNotice titles={titles} />
      <Waiting door={door} titleOf={titleOf} />
      <Decided door={door} titleOf={titleOf} />
    </section>
  );
}

function Waiting({ door, titleOf }: { door: Door; titleOf: TitleOf }) {
  const load = useCallback(() => listPending(door), [door]);
  const pending = useLatest(load);
  return (
    <section aria-label="Waiting for a decision" className="statement-group">
      <h2>Waiting for a decision</h2>
      <Load retry={false} state={pending} label="the waiting versions">
        {(items) =>
          items.length === 0 ? (
            <p>No design version waits for a decision.</p>
          ) : (
            <ul>
              {items.map((item) => (
                <li key={item.artifact_ref.canonical_digest}>
                  <Link to={approvalPath(item.scenario_id, item.artifact_ref.version)}>
                    {titleOf(item.scenario_id)}, design version {item.artifact_ref.version}
                  </Link>{" "}
                  <span className="muted">
                    ID <code>{item.scenario_id}</code>, technical name <code>{item.scenario_slug}</code>
                  </span>{" "}
                  <Digest value={item.artifact_ref.canonical_digest} />
                  <p>
                    Requested: {levelWords(item.authority_level)}. Written by {who(item.author)}, {when(item.created_at)}.
                  </p>
                </li>
              ))}
            </ul>
          )
        }
      </Load>
    </section>
  );
}

function Decided({ door, titleOf }: { door: Door; titleOf: TitleOf }) {
  const load = useCallback(
    async () => ({ approvals: await listDesignApprovals(door), rejections: await listRejections(door) }),
    [door],
  );
  const decided = useLatest(load);
  return (
    <section aria-label="Decided" className="statement-group">
      <h2>Decided</h2>
      <Load retry={false} state={decided} label="the decisions">
        {({ approvals, rejections }) =>
          approvals.length + rejections.length === 0 ? (
            <p>No design version has been decided.</p>
          ) : (
            <ul>
              {approvals.map((item) => (
                <li key={item.binding_id}>
                  <Link to={approvalPath(item.scenario_id, item.artifact_ref.version)}>
                    {titleOf(item.scenario_id)}, design version {item.artifact_ref.version}
                  </Link>{" "}
                  <span className="muted">
                    (ID <code>{item.scenario_id}</code>)
                  </span>
                  :{" "}
                  {item.verdict === "UNVERIFIED"
                    ? `approval not confirmed: a record names ${item.approver.principal_id}`
                    : `approved by ${item.approver.principal_id}`}
                  , {when(item.decided_at)}
                  {item.status === "SUPERSEDED" ? " - superseded by a newer version" : ""}
                  <p className="user-text">Reason: {item.reason ?? "none recorded"}</p>
                </li>
              ))}
              {rejections.map((item) => (
                <li key={item.rejection_id}>
                  <Link to={approvalPath(item.scenario_id, item.artifact_ref.version)}>
                    {titleOf(item.scenario_id)}, design version {item.artifact_ref.version}
                  </Link>{" "}
                  <span className="muted">
                    (ID <code>{item.scenario_id}</code>)
                  </span>
                  : rejected by {item.rejected_by.principal_id}, {when(item.decided_at)}
                  {item.status === "SUPERSEDED" ? " - superseded by a newer version" : ""}
                  <p className="user-text">Reason: {item.reason}</p>
                </li>
              ))}
            </ul>
          )
        }
      </Load>
    </section>
  );
}

export function ApprovalDetail() {
  const door = useDoor();
  const { scenarioId = "", version = "" } = useParams();
  if (!door.workspace) {
    return <NeedsWorkspace />;
  }
  return <Detail key={`${scenarioId} ${version}`} door={door} scenarioId={scenarioId} version={Number(version)} />;
}

function Detail({ door, scenarioId, version }: { door: Door; scenarioId: string; version: number }) {
  const load = useCallback(() => readReviewed(door, scenarioId, version), [door, scenarioId, version]);
  const loaded = useLatest(load);
  const { titles, titleOf } = useTitles(door);
  const action = useAction();
  return (
    <section aria-label="Approval request">
      <h1>
        Approval of {titleOf(scenarioId)}, design version {version}
      </h1>
      <p className="muted">
        Scenario ID <code>{scenarioId}</code>
      </p>
      <p>
        <Link to="/approvals">Back to the approval inbox</Link>
      </p>
      <TitlesNotice titles={titles} />
      <Load retry={false} state={loaded} label="the approval package">
        {(reviewed: Reviewed) => (
          <>
            <PackageView reviewed={reviewed} />
            {isOpen(reviewed.pack) ? (
              <Decide door={door} pack={reviewed.pack} action={action} decided={loaded.reload} />
            ) : null}
          </>
        )}
      </Load>
      <ActionFeedback banner action={action} />
    </section>
  );
}
