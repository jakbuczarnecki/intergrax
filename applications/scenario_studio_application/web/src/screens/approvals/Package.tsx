// What an approver reads before deciding. Every statement is shown as the service stored it (UXF-R0-02, 06, 10, 25).

import { Banner } from "../../components/Banner";
import { Notices } from "../shared/Notices";
import { VersionLine } from "../shared/parts";
import { PreviousRun, RuleGaps } from "../shared/rules";
import { levelWords, when, who } from "../shared/words";
import { designApproval } from "../shared/approvals";
import { unverifiedApproval, type Reviewed } from "./reads";
import { Headline, Frame, SuccessChecks } from "./PackageIntent";
import { Parts, PlatformParts, Unconfirmed } from "./PackageDesign";
import { Tests, Connections, Changes } from "./PackageEvidence";

/** The final decision on this version, when one exists. */
export function Outcome({ reviewed }: { reviewed: Reviewed }) {
  const { pack } = reviewed;
  const approval = designApproval(pack);
  const unverified = unverifiedApproval(pack);
  return (
    <>
      {pack.status === "SUPERSEDED" ? (
        <Banner tone="warning">A newer version of the design exists. This version cannot be decided any more.</Banner>
      ) : null}
      {approval ? (
        <Banner tone="ok">
          Approved by {approval.approver.principal_id}, {when(approval.decided_at)}. Reason:{" "}
          {approval.reason ?? "none recorded"}
        </Banner>
      ) : null}
      {unverified ? (
        <Banner tone="warning">
          An approval by {unverified.approver.principal_id} is recorded, but the decision records do not confirm it. It
          does not count as an approval.
        </Banner>
      ) : null}
      {pack.rejection ? (
        <Banner tone="danger">
          Rejected by {pack.rejection.rejected_by.principal_id}, {when(pack.rejection.decided_at)}. A rejection is final
          for this version. Reason: {pack.rejection.reason}
        </Banner>
      ) : null}
    </>
  );
}

export function PackageView({ reviewed }: { reviewed: Reviewed }) {
  const { pack } = reviewed;
  return (
    <>
      <Outcome reviewed={reviewed} />
      <section aria-label="Read this first" className="statement-group">
        <h2>Read this first</h2>
        <RuleGaps checks={pack.rule_checks} hasDesign hasPlan={pack.test_plan !== null} />
        <Notices notices={pack.specification_notices} />
        <PreviousRun run={pack.previous_run} />
      </section>
      <Headline reviewed={reviewed} />
      <p>
        <strong>Requested: {levelWords(pack.authority_level)}, for this version only.</strong> Sandbox only: an approval
        does not allow any production use. Expiry date of an approval: not recorded. Withdrawal of an approval: the service has none. Risk
        owner: not recorded. Limit of the total cost: not recorded.
      </p>
      <SuccessChecks reviewed={reviewed} />
      <Frame reviewed={reviewed} />
      <Parts reviewed={reviewed} />
      <PlatformParts reviewed={reviewed} />
      <Unconfirmed reviewed={reviewed} />
      <Tests reviewed={reviewed} />
      <Connections reviewed={reviewed} />
      <Changes reviewed={reviewed} />
      <section aria-label="Who may decide" className="statement-group">
        <h2>Who may decide</h2>
        <p>
          A person with approval rights in this workspace may decide. A person who wrote a version of this design or of
          its specification may not decide it; a person who only answered interview questions may. The service checks both
          and does not name the people who have the right.
        </p>
        <p>
          Written by {who(pack.author)}. Cannot decide, because they contributed:{" "}
          {pack.contributors.map((person) => who(person)).join(", ")}.
        </p>
      </section>
      <VersionLine name="Design" record={pack.artifact_ref} />
    </>
  );
}
