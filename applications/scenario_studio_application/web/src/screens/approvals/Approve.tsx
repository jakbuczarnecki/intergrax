// SCR-07: the approval package of the scenario's design and how it reaches an approver. Nothing is requested.
import { useCallback } from "react";
import { Link, useParams } from "react-router";
import { stepPath } from "../../shell/steps";
import { NeedsWorkspace, Load } from "../shared/parts";
import type { Door } from "../shared/reads";
import { useScenario } from "../shared/scenario";
import { useLatest } from "../shared/hooks";
import { PackageView } from "./Package";
import { approvalPath } from "./paths";
import { isOpen, readReviewed, type Reviewed } from "./reads";

export function Approve() {
  const { door, data, error, scenarioId, loading, reload } = useScenario();
  const { version: linked } = useParams();
  if (!door.workspace) {
    return <NeedsWorkspace />;
  }
  return (
    <section aria-label="Approve">
      <h1>Approve</h1>
      <Load retry={false} state={{ data, error, loading, reload }} label="the design">
        {({ artifacts }) => {
          const design = artifacts.find((item) => item.kind === "blueprint");
          const version = Number(linked) || design?.latest_version;
          return version ? (
            <Request key={version} door={door} scenarioId={scenarioId} version={version} />
          ) : (
            <p>
              No design is recorded yet, so there is nothing to approve.{" "}
              <Link to={stepPath(scenarioId, "design")}>Go to Design</Link>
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
  return (
    <Load retry={false} state={loaded} label="the approval package">
      {(reviewed: Reviewed) => (
        <>
          <section aria-label="How it reaches an approver" className="statement-group">
            <h2>How it reaches an approver</h2>
            {isOpen(reviewed.pack) ? (
              <p>
                There is nothing to send. The approval inbox lists every current design version that has no decision. Ask
                a person with approval rights to open{" "}
                <Link to={approvalPath(scenarioId, version)}>this version in the approval inbox</Link>.
              </p>
            ) : (
              <p>
                This version is not waiting for a decision.{" "}
                <Link to={approvalPath(scenarioId, version)}>Open it in the approval inbox</Link>
              </p>
            )}
          </section>
          <PackageView reviewed={reviewed} />
        </>
      )}
    </Load>
  );
}
