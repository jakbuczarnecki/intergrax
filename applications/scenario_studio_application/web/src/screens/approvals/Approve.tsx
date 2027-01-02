// SCR-07: the approval package of the scenario's design and how it reaches an approver. Nothing is requested.
import { useCallback } from "react";
import { Link, useParams } from "react-router";
import { stepPath } from "../shared/steps";
import { NeedsWorkspace, Load } from "../shared/parts";
import type { Door } from "../shared/reads";
import { useScenario } from "../shared/scenario";
import { useLatest } from "../shared/hooks";
import { PackageView } from "./Package";
import { approvalPath } from "./paths";
import { isOpen, readReviewed, type Reviewed } from "./reads";
import { approvalScreenTexts } from "../../language/catalog/screens/approvals";
import { useTexts } from "../../language/context";

export function Approve() {
  const scenario = useScenario();
  const { door, scenarioId } = scenario;
  const { version: linked } = useParams();
  const t = useTexts(approvalScreenTexts);
  if (!door.workspace) {
    return <NeedsWorkspace />;
  }
  return (
    <section aria-label={t.approve}>
      <h1>{t.approve}</h1>
      <Load retry={false} state={scenario} label={t.theDesign}>
        {({ artifacts }) => {
          const design = artifacts.find((item) => item.kind === "blueprint");
          const version = Number(linked) || design?.latest_version;
          return version ? (
            <Request key={version} door={door} scenarioId={scenarioId} version={version} />
          ) : (
            <p>
              {t.nothingToApprove}{" "}
              <Link to={stepPath(scenarioId, "design")}>{t.goToDesign}</Link>
            </p>
          );
        }}
      </Load>
    </section>
  );
}

function Request({ door, scenarioId, version }: { door: Door; scenarioId: string; version: number }) {
  const load = useCallback(() => readReviewed(door, scenarioId, version), [door, scenarioId, version]);
  const loaded = useLatest(load);
  const t = useTexts(approvalScreenTexts);
  return (
    <Load retry={false} state={loaded} label={t.thePackage}>
      {(reviewed: Reviewed) => (
        <>
          <section aria-label={t.reachesHeading} className="statement-group">
            <h2>{t.reachesHeading}</h2>
            {isOpen(reviewed.pack) ? (
              <p>
                {t.nothingToSend}{" "}
                <Link to={approvalPath(scenarioId, version)}>{t.thisVersionLink}</Link>.
              </p>
            ) : (
              <p>
                {t.notWaiting}{" "}
                <Link to={approvalPath(scenarioId, version)}>{t.openInInbox}</Link>
              </p>
            )}
          </section>
          <PackageView reviewed={reviewed} />
        </>
      )}
    </Load>
  );
}
