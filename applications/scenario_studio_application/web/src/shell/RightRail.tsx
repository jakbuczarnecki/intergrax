// The right rail of UX section 2: why the step is where it is, what to correct, its evidence and its version.
import { shellTexts } from "../language/catalog/shell";
import { useLanguage, useTexts } from "../language/context";
import { Button } from "../components/Button";
import { ErrorPanel } from "../screens/shared/ErrorPanel";
import { StatusChip } from "../components/StatusChip";
import { useScenario } from "../screens/shared/scenario";
import { formatMoment } from "../language/format";
import { Tech } from "../screens/shared/parts";
import { OpenRecord } from "../screens/shared/record";
import { StepStatusChip } from "../screens/shared/ScenarioState";
import type { StepSlug } from "../screens/shared/steps";
import { useSteps, type StepView } from "./useSteps";
import { useCodes } from "../screens/shared/serverCodes";
import { useStepSentence } from "../screens/shared/stepSentences";
import { OldContent } from "../screens/shared/parts";
import { ServiceSentence } from "../screens/shared/ServiceSentence";
import { OPEN_QUESTION } from "../language/catalog/codes/phrases";

const ISSUES_IN_VIEW = 5;

export function RightRail({ slug, version }: { slug: StepSlug; version: string | undefined }) {
  const { data: scenario } = useScenario();
  const { data, error, stale, reload } = useSteps();
  const t = useTexts(shellTexts);
  const step = data?.steps.find((item) => item.step_id === slug);
  return (
    <aside className="right-rail" aria-label={t.context}>
      {error ? (
        <>
          <ErrorPanel error={error} />
          <Button onClick={reload}>{t.readStepsAgain}</Button>
        </>
      ) : null}
      {step && stale ? <OldContent label={t.theExplanation} error={error} /> : null}
      {step ? (
        <Context step={step} />
      ) : (
        <>
          <h2>{t.whyHeading}</h2>
          <p className="muted">
            {scenario && !scenario.summary
              ? t.noSuchScenario
              : error
                ? t.explanationUnread
                : t.explanationNotLoaded}
          </p>
        </>
      )}
      <h2>{t.versionHeading}</h2>
      {step ? (
        <p>{step.record_ref ? t.currentVersion(step.record_ref.version) : t.nothingStored}</p>
      ) : null}
      {version ? <p>{t.linkNames(version)}</p> : null}
    </aside>
  );
}

function Context({ step }: { step: StepView }) {
  const t = useTexts(shellTexts);
  const { language } = useLanguage();
  const { scenarioId } = useScenario();
  const said = useStepSentence();
  return (
    <>
      <h2>{t.whyHeading}</h2>
      <p><ServiceSentence message={step.purpose} /></p>
      <p>
        {step.status ? <StepStatusChip status={step.status} /> : <StatusChip tone="neutral" label={t.statusUnknown} />}
      </p>
      {step.reason ? <p><ServiceSentence message={step.reason} /></p> : null}
      {step.since ? <p>{t.since(formatMoment(language, step.since))}</p> : null}
      <h3>{t.needed}</h3>
      <p><ServiceSentence message={step.needed} /></p>
      <h2>{t.issuesHeading}</h2>
      <Issues issues={step.issues} />
      <h2>{t.evidenceHeading}</h2>
      {step.evidence.length === 0 ? (
        <p className="muted">{t.noEvidence}</p>
      ) : (
        <ul>
          {step.evidence.map((item) => {
            const target = item.artifact_ref ?? item.evidence_ref;
            return (
              <li key={target ? JSON.stringify(target) : item.name}>
                {target ? <OpenRecord scenarioId={scenarioId} target={target} name={said(item.name)} /> : said(item.name)}
              </li>
            );
          })}
        </ul>
      )}
    </>
  );
}

function Issues({ issues }: { issues: StepView["issues"] }) {
  const t = useTexts(shellTexts);
  const { issueText } = useCodes();
  if (issues.length === 0) {
    return <p className="muted">{t.noIssue}</p>;
  }
  const list = (
    <ul>
      {issues.map((issue, index) => (
        <li key={index} className="user-text">
          {issue.message.startsWith(OPEN_QUESTION) ? (
            issueText(issue.message)
          ) : (
            <ServiceSentence message={issue.message} code={issue.code ?? undefined} source={issueText(issue.message)} />
          )}
        </li>
      ))}
    </ul>
  );
  const coded = issues.filter((issue) => issue.code);
  return (
    <>
      {issues.length > ISSUES_IN_VIEW ? (
        <details>
          <summary>{t.issues(issues.length)}</summary>
          {list}
        </details>
      ) : (
        list
      )}
      {coded.length === 0 ? null : (
        <Tech>
          <ul>
            {coded.map((issue, index) => (
              <li key={index}>
                <code>{issue.code}</code> {issue.pointer ? <code>{issue.pointer}</code> : null}
              </li>
            ))}
          </ul>
        </Tech>
      )}
    </>
  );
}
