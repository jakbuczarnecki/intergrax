// The acceptance cases of an approved design: a person states them once; the test plan and the mission get the same
// value. The service gives the locked cases to nobody, so the person saves them as a file.

import { Link } from "react-router";
import { stepPath } from "../shared/steps";
import { listMissions } from "../shared/runIds";
import { readApprovedDesign } from "../shared/authoring";
import type { Schemas, Scope } from "../shared/api";
import { useLoad } from "../shared/hooks";
import { Load } from "../shared/parts";
import { Form } from "./LockForm";
import { testMissionTexts } from "../../language/catalog/screens/testMission";
import { useTexts } from "../../language/context";

/** The mission a person leads towards the goal of this design. */
export const humanLed = (item: Schemas["MissionSummary"]) =>
  item.goal_digest !== null && item.execution_mode !== "BOUNDED_AUTONOMOUS";

/** Offered until the newest design has its test plan and its goal a mission; afterwards only the file remains. */
export function PlanTests({ scope, onPlanned }: { scope: Scope; onPlanned: () => void }) {
  const t = useTexts(testMissionTexts);
  const design = useLoad(`plan-design ${scope.workspace} ${scope.scenarioId}`, async () => {
    const found = await readApprovedDesign(scope);
    return found && { ...found, missions: await listMissions(scope) };
  });
  return (
    <Load state={design} label={t.theDesign}>
      {(found) => {
        if (!found || !found.approval) {
          return (
            <p>
              {t.planAfterApproval}{" "}
              <Link to={stepPath(scope.scenarioId, "approve")}>{t.goToApprove}</Link>
            </p>
          );
        }
        return (
          <Form
            scope={scope}
            design={found}
            planned={found.testPlan?.blueprint_ref.canonical_digest === found.blueprint.canonical_digest}
            locked={found.missions.some(
              (item) => humanLed(item) && item.goal_digest === found.blueprint.specification_ref.canonical_digest,
            )}
            onSent={() => {
              design.reload();
              onPlanned();
            }}
          />
        );
      }}
    </Load>
  );
}
