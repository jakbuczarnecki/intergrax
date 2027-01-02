// What an approver reads before deciding. Every statement is shown as the service stored it (UXF-R0-02, 06, 10, 25).

import { Banner } from "../../components/Banner";
import { Notices } from "../shared/Notices";
import { VersionLine } from "../shared/parts";
import { PreviousRun, RuleGaps } from "../shared/rules";
import { useWords } from "../shared/words";
import { approvalPackageTexts } from "../../language/catalog/screens/approvalPackage";
import { useTexts } from "../../language/context";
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
  const t = useTexts(approvalPackageTexts);
  const { when } = useWords();
  return (
    <>
      {pack.status === "SUPERSEDED" ? <Banner tone="warning">{t.newer}</Banner> : null}
      {approval ? (
        <Banner tone="ok">
          {t.approvedBy(approval.approver.principal_id, when(approval.decided_at), approval.reason ?? t.noneRecorded)}
        </Banner>
      ) : null}
      {unverified ? <Banner tone="warning">{t.unverified(unverified.approver.principal_id)}</Banner> : null}
      {pack.rejection ? (
        <Banner tone="danger">
          {t.rejectedBy(
            pack.rejection.rejected_by.principal_id,
            when(pack.rejection.decided_at),
            pack.rejection.reason,
          )}
        </Banner>
      ) : null}
    </>
  );
}

export function PackageView({ reviewed }: { reviewed: Reviewed }) {
  const { pack } = reviewed;
  const t = useTexts(approvalPackageTexts);
  const { levelWords, who } = useWords();
  return (
    <>
      <Outcome reviewed={reviewed} />
      <section aria-label={t.readFirst} className="statement-group">
        <h2>{t.readFirst}</h2>
        <RuleGaps checks={pack.rule_checks} hasDesign hasPlan={pack.test_plan !== null} />
        <Notices notices={pack.specification_notices} />
        <PreviousRun run={pack.previous_run} />
      </section>
      <Headline reviewed={reviewed} />
      <p>
        <strong>{t.requestedLevel(levelWords(pack.authority_level))}</strong> {t.sandboxTerms}
      </p>
      <SuccessChecks reviewed={reviewed} />
      <Frame reviewed={reviewed} />
      <Parts reviewed={reviewed} />
      <PlatformParts reviewed={reviewed} />
      <Unconfirmed reviewed={reviewed} />
      <Tests reviewed={reviewed} />
      <Connections reviewed={reviewed} />
      <Changes reviewed={reviewed} />
      <section aria-label={t.whoMayDecide} className="statement-group">
        <h2>{t.whoMayDecide}</h2>
        <p>{t.whoRule}</p>
        <p>{t.contributors(who(pack.author), pack.contributors.map((person) => who(person)).join(", "))}</p>
      </section>
      <VersionLine name={t.designRecord} record={pack.artifact_ref} />
    </>
  );
}
