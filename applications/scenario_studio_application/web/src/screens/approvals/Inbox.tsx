// SCR-08: the versions waiting for a decision, the decisions taken, and one version to decide.
import { useCallback, useMemo } from "react";
import { Link, useParams } from "react-router";
import { useSession } from "../../auth/session";
import { Digest } from "../../components/Digest";
import { ActionFeedback, NeedsWorkspace, Load } from "../shared/parts";
import { useAction, useLatest, type Loaded } from "../shared/hooks";
import { listScenarios, type Door } from "../shared/reads";
import { useWords } from "../shared/words";
import { approvalScreenTexts } from "../../language/catalog/screens/approvals";
import { useTexts } from "../../language/context";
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
  const t = useTexts(approvalScreenTexts);
  const { data } = titles;
  return {
    titles,
    titleOf: (scenarioId) => (data?.has(scenarioId) ? (data.get(scenarioId) ?? t.noTitle) : scenarioId),
  };
}

/** Says when the titles on the page are old or could not be read; the IDs stand in for them. */
function TitlesNotice({ titles }: { titles: Loaded<Map<string, string | null>> }) {
  const t = useTexts(approvalScreenTexts);
  return titles.stale ? (
    <Load state={titles} label={t.theTitles}>
      {() => null}
    </Load>
  ) : null;
}

export function Inbox() {
  const door = useDoor();
  const { titles, titleOf } = useTitles(door);
  const t = useTexts(approvalScreenTexts);
  if (!door.workspace) {
    return <NeedsWorkspace />;
  }
  return (
    <section aria-label={t.inbox}>
      <h1>{t.inbox}</h1>
      <p>{t.inboxIntro}</p>
      <TitlesNotice titles={titles} />
      <Waiting door={door} titleOf={titleOf} />
      <Decided door={door} titleOf={titleOf} />
    </section>
  );
}

function Waiting({ door, titleOf }: { door: Door; titleOf: TitleOf }) {
  const load = useCallback(() => listPending(door), [door]);
  const pending = useLatest(load);
  const t = useTexts(approvalScreenTexts);
  const { levelWords, when, who } = useWords();
  return (
    <section aria-label={t.waiting} className="statement-group">
      <h2>{t.waiting}</h2>
      <Load retry={false} state={pending} label={t.theWaiting}>
        {(items) =>
          items.length === 0 ? (
            <p>{t.noneWaiting}</p>
          ) : (
            <ul>
              {items.map((item) => (
                <li key={item.artifact_ref.canonical_digest}>
                  <Link to={approvalPath(item.scenario_id, item.artifact_ref.version)}>
                    {t.item(titleOf(item.scenario_id), item.artifact_ref.version)}
                  </Link>{" "}
                  <span className="muted">
                    {t.id} <code>{item.scenario_id}</code>, {t.technicalName} <code>{item.scenario_slug}</code>
                  </span>{" "}
                  <Digest value={item.artifact_ref.canonical_digest} />
                  <p>{t.requested(levelWords(item.authority_level), who(item.author), when(item.created_at))}</p>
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
  const t = useTexts(approvalScreenTexts);
  const { when } = useWords();
  return (
    <section aria-label={t.decided} className="statement-group">
      <h2>{t.decided}</h2>
      <Load retry={false} state={decided} label={t.theDecisions}>
        {({ approvals, rejections }) =>
          approvals.length + rejections.length === 0 ? (
            <p>{t.noneDecided}</p>
          ) : (
            <ul>
              {approvals.map((item) => (
                <li key={item.binding_id}>
                  <Link to={approvalPath(item.scenario_id, item.artifact_ref.version)}>
                    {t.item(titleOf(item.scenario_id), item.artifact_ref.version)}
                  </Link>{" "}
                  <span className="muted">
                    ({t.id} <code>{item.scenario_id}</code>)
                  </span>
                  :{" "}
                  {item.verdict === "UNVERIFIED"
                    ? t.notConfirmed(item.approver.principal_id)
                    : t.approvedBy(item.approver.principal_id)}
                  , {when(item.decided_at)}
                  {item.status === "SUPERSEDED" ? t.superseded : ""}
                  <p className="user-text">{t.reasonOf(item.reason ?? t.noneRecorded)}</p>
                </li>
              ))}
              {rejections.map((item) => (
                <li key={item.rejection_id}>
                  <Link to={approvalPath(item.scenario_id, item.artifact_ref.version)}>
                    {t.item(titleOf(item.scenario_id), item.artifact_ref.version)}
                  </Link>{" "}
                  <span className="muted">
                    ({t.id} <code>{item.scenario_id}</code>)
                  </span>
                  : {t.rejectedBy(item.rejected_by.principal_id, when(item.decided_at))}
                  {item.status === "SUPERSEDED" ? t.superseded : ""}
                  <p className="user-text">{t.reasonOf(item.reason)}</p>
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
  const t = useTexts(approvalScreenTexts);
  return (
    <section aria-label={t.requestRegion}>
      <h1>{t.approvalOf(titleOf(scenarioId), version)}</h1>
      <p className="muted">
        {t.scenarioId} <code>{scenarioId}</code>
      </p>
      <p>
        <Link to="/approvals">{t.back}</Link>
      </p>
      <TitlesNotice titles={titles} />
      <Load retry={false} state={loaded} label={t.thePackage}>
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
