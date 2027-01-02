// SCR-14 Resume: where the scenario stands, from the lifecycle summary and the saved session.
import { useCallback } from "react";
import { Link, useParams } from "react-router";
import { DescriptionList, Term } from "../../components/DescriptionList";
import { Tech } from "../shared/parts";
import { SfxError } from "../../api/errors";
import { Banner } from "../../components/Banner";
import { EmptyState } from "../../components/states";
import { ScenarioName } from "../shared/ScenarioState";
import { findStep, STEPS, stepPath } from "../shared/steps";
import { resumeTexts } from "../../language/catalog/screens/resumeTimeline";
import { shellTexts } from "../../language/catalog/shell";
import { useTexts } from "../../language/context";
import { NeedsWorkspace, Load, VersionLine } from "../shared/parts";
import { ScenarioProvider, useScenario, type ScenarioData } from "../shared/scenario";
import type { SessionState } from "../shared/types";
import { useLatest } from "../shared/hooks";
import { useWords } from "../shared/words";
import { ServerCode } from "../shared/ServerCode";

/** What a person types in the IDE; the same in every language. */
const SESSION_COMMAND = "/sfx-session";

/** Records of a newer version than the one the session was saved with. */
function changes(session: SessionState, data: ScenarioData) {
  return session.active_artifact_refs.flatMap((ref) => {
    const artifact = data.artifacts.find((item) => item.artifact_id === ref.artifact_id);
    return artifact && artifact.latest_version > ref.version
      ? [{ kind: artifact.kind, had: ref.version, now: artifact.latest_version }]
      : [];
  });
}

function Saved({ data }: { data: ScenarioData }) {
  const { door, scenarioId } = useScenario();
  const load = useCallback(async (): Promise<SessionState | null> => {
    try {
      const { record } = await door.client.call(
        "resume_session",
        { workspace_id: door.workspace, scenario_id: scenarioId },
        { workspace: door.workspace },
      );
      return record;
    } catch (error) {
      if (error instanceof SfxError && error.code === "sfx.persistence.not_found") {
        return null;
      }
      throw error;
    }
  }, [door, scenarioId]);
  const session = useLatest(load);
  const t = useTexts(resumeTexts);
  const { step: stepNames } = useTexts(shellTexts);
  const { kindWords, when, who, words } = useWords();

  return (
    <Load retry={false} state={session} label={t.theSession}>
      {(state) => {
        if (!state) {
          return <p>{t.noSession}</p>;
        }
        const stage = findStep(state.current_stage.toLowerCase());
        const newer = changes(state, data);
        return (
          <>
            <h2>{t.savedHeading}</h2>
            <DescriptionList>
              <Term name={t.step}>{stage ? stepNames[stage.slug] : state.current_stage}</Term>
              <Term name={t.saved}>{t.savedBy(when(state.created_at), who(state.created_by), words(state.door))}</Term>
              <Term name={t.openQuestions}>
                {state.pending_question_ids.length === 0 ? t.none : state.pending_question_ids.length}
              </Term>
            </DescriptionList>
            {newer.length > 0 ? (
              <Banner tone="warning">
                <p>{t.changed}</p>
                <ul>
                  {newer.map((item) => (
                    <li key={item.kind}>{t.versionChange(kindWords(item.kind), item.had, item.now)}</li>
                  ))}
                </ul>
              </Banner>
            ) : null}
            {stage ? (
              <p>
                <Link to={stepPath(scenarioId, stage.slug)}>{t.resumeAt(stepNames[stage.slug])}</Link>
              </p>
            ) : null}
            <p>
              {t.inIde} <code>{SESSION_COMMAND}</code> {t.resumeFor} <code>{scenarioId}</code>.
            </p>
            <Tech>
              <VersionLine name={t.session} record={state} />
              <p>{t.questionIds(state.pending_question_ids.join(", ") || t.none)}</p>
              <p>{t.cursor(state.resume_cursor ?? t.none)}</p>
            </Tech>
          </>
        );
      }}
    </Load>
  );
}

function Body() {
  const scenario = useScenario();
  const t = useTexts(resumeTexts);
  const { step: stepNames } = useTexts(shellTexts);
  const { stateWords, when, who } = useWords();
  if (!scenario.door.workspace) {
    return <NeedsWorkspace />;
  }
  return (
    <Load retry={false} state={scenario} label={t.theScenario}>
      {(data) =>
        data.summary ? (
          <>
            <DescriptionList>
              <Term name={t.state}>{stateWords(data.summary.state)}</Term>
              <Term name={t.lastStep}>
                {data.summary.last_step ? <ServerCode value={data.summary.last_step} /> : t.notRecorded}
              </Term>
              <Term name={t.by}>
                {who(data.summary.last_actor)}, {when(data.summary.updated_at)}
              </Term>
            </DescriptionList>
            <ul className="step-links">
              {STEPS.map((step) => (
                <li key={step.slug}>
                  <Link to={stepPath(scenario.scenarioId, step.slug)}>{t.open(stepNames[step.slug])}</Link>
                </li>
              ))}
            </ul>
            <Saved data={data} />
          </>
        ) : (
          <EmptyState title={t.noScenario}>
            <p>
              <Link to={stepPath(scenario.scenarioId, "describe")}>{t.describeNew}</Link>
            </p>
          </EmptyState>
        )
      }
    </Load>
  );
}

export function Resume() {
  const { scenarioId = "" } = useParams();
  const t = useTexts(resumeTexts);
  return (
    <ScenarioProvider key={scenarioId} scenarioId={scenarioId}>
      <section className="panel">
        <h1>{t.title}</h1>
        <p>
          {t.scenario} <ScenarioName />
        </p>
        <Body />
      </section>
    </ScenarioProvider>
  );
}
