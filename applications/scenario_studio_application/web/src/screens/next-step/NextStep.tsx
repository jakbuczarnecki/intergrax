// The next step: which scenario to build next, with the finding behind each proposal and the links it would have.
// A person chooses; the service orders the proposals and records the choice.
import { Link } from "react-router";
import { Button } from "../../components/Button";
import { DescriptionList, Term } from "../../components/DescriptionList";
import { TextArea } from "../../components/TextArea";
import { EmptyState } from "../../components/states";
import { nextStepTexts } from "../../language/catalog/screens/nextStep";
import { useLanguage, useTexts } from "../../language/context";
import { formatMoment } from "../../language/format";
import { useSession } from "../../auth/session";
import { useDraft } from "../shared/drafts";
import { OpenScenarioForm } from "../shared/OpenScenarioForm";
import { ActionFeedback, Load, NeedsWorkspace } from "../shared/parts";
import { ScreenIntro } from "../shared/ScreenIntro";
import { useWords } from "../shared/words";
import { useNextStep, type Candidate, type NextStepModel, type Proposal } from "./useNextStep";
import { ServiceSentence } from "../shared/ServiceSentence";

export function NextStep() {
  const t = useTexts(nextStepTexts);
  const { workspace } = useSession();
  return (
    <section aria-label={t.title}>
      <h1>{t.title}</h1>
      {workspace ? (
        <Proposals />
      ) : (
        <>
          <ScreenIntro question={t.question} next={t.nextChoose} />
          <NeedsWorkspace />
        </>
      )}
    </section>
  );
}

function Proposals() {
  const t = useTexts(nextStepTexts);
  const model = useNextStep();
  const candidates = model.proposal.data?.candidates;
  const next = candidates?.some((item) => item.state === "ACCEPTED")
    ? t.nextOpen
    : candidates?.length === 0
      ? t.nextNone
      : t.nextChoose;
  return (
    <>
      <ScreenIntro question={t.question} next={next} />
      <ActionFeedback action={model.action} banner />
      {model.opened ? (
        <p>
          <Link to={`/scenarios/${encodeURIComponent(model.opened)}`}>{t.openLink(model.opened)}</Link>
        </p>
      ) : null}
      <Load state={model.proposal} label={t.what}>
        {(proposal) => <Content proposal={proposal} model={model} />}
      </Load>
    </>
  );
}

function Content({ proposal, model }: { proposal: Proposal; model: NextStepModel }) {
  const t = useTexts(nextStepTexts);
  return (
    <>
      <p>
        {t.order} {proposal.ordering_rule}{" "}
        <ServiceSentence message={proposal.statement} source={proposal.statement} />
      </p>
      {proposal.candidates.length ? (
        proposal.candidates.map((candidate) => (
          <Card key={candidate.opportunity_id} candidate={candidate} digest={proposal.proposal_digest} model={model} />
        ))
      ) : (
        <EmptyState title={t.emptyTitle}>
          <p>{t.empty}</p>
        </EmptyState>
      )}
    </>
  );
}

function Card({ candidate, digest, model }: { candidate: Candidate; digest: string; model: NextStepModel }) {
  const t = useTexts(nextStepTexts);
  const { language } = useLanguage();
  const { words } = useWords();
  const id = candidate.opportunity_id;
  const [reason, setReason, clearReason] = useDraft(`next-step-reason:${id}`, "");
  const title = t.proposal(candidate.rank, id);
  const amounts = candidate.amounts.map((item) => `${item.currency} ${item.amount}`).join(", ");
  return (
    <section aria-label={title}>
      <h2>{title}</h2>
      <DescriptionList>
        <Term name={t.state}>{words(candidate.state)}</Term>
        <Term name={t.losses}>{amounts || t.noAmounts}</Term>
        <Term name={t.runs}>{candidate.runs_seen}</Term>
        <Term name={t.firstSeen}>{formatMoment(language, candidate.first_seen)}</Term>
        <Term name={t.evidence}>{candidate.evidence_refs.join(", ")}</Term>
      </DescriptionList>
      <h3>{t.findings}</h3>
      <ul>
        {candidate.findings.map((finding) => (
          <li key={finding.finding_digest}>{t.finding(finding.finding_id, finding.scenario_id, finding.run_id)}</li>
        ))}
      </ul>
      <h3>{t.links}</h3>
      {candidate.candidate_links.length ? (
        <>
          <ul>
            {candidate.candidate_links.map((link) => (
              <li key={`${link.source_scenario_id} ${link.output_id} ${link.basis}`}>
                {t.link(link.source_scenario_id, link.output_id, words(link.kind), link.meaning, words(link.basis))}
              </li>
            ))}
          </ul>
          <p className="muted">{t.notConfirmed}</p>
        </>
      ) : (
        <p>{t.noLinks}</p>
      )}
      <h3>{t.unknowns}</h3>
      <ul>
        {candidate.unknowns.map((unknown) => (
          <li key={unknown}>{unknown}</li>
        ))}
      </ul>
      {candidate.state === "ACCEPTED" ? (
        <>
          <p>{t.alreadyChosen}</p>
          <OpenScenarioForm opportunityId={id} open={model.open} />
        </>
      ) : (
        <>
          <TextArea label={t.reason} rows={2} value={reason} onChange={setReason} />
          <Button
            authority="L2"
            disabledReason={reason.trim() ? undefined : t.reasonMissing}
            onClick={() => model.choose(digest, id, reason.trim(), clearReason)}
          >
            {t.choose(id)}
          </Button>
        </>
      )}
    </section>
  );
}
