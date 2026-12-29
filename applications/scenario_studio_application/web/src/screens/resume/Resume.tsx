// SCR-14 Resume: where the scenario stands, from the lifecycle summary and the saved session.
import { useCallback } from "react";
import { Link, useParams } from "react-router";
import { SfxError } from "../../api/errors";
import { Banner } from "../../components/Banner";
import { EmptyState } from "../../components/states";
import { ScenarioName } from "../../shell/ScenarioState";
import { findStep, stepPath } from "../../shell/steps";
import { NeedsWorkspace, Ready, VersionLine } from "../common-c/parts";
import { ScenarioProvider, useScenario, type ScenarioData } from "../common-c/scenario";
import type { SessionState } from "../common-c/types";
import { useLoad } from "../common-c/useLoad";
import { kindWords, stateWords, when, who } from "../common-c/words";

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
  const session = useLoad(load);

  return (
    <Ready load={session} label="the saved session">
      {(state) => {
        if (!state) {
          return (
            <p>
              No session was saved for this scenario. Studio cannot save one yet; open a step above. The command line and
              the IDE can save a session.
            </p>
          );
        }
        const stage = findStep(state.current_stage.toLowerCase());
        const newer = changes(state, data);
        return (
          <>
            <h2>Saved session</h2>
            <dl>
              <dt>Step</dt>
              <dd>{stage?.label ?? state.current_stage}</dd>
              <dt>Saved</dt>
              <dd>
                {when(state.created_at)} by {who(state.created_by)}, from {state.door}
              </dd>
              <dt>Open questions</dt>
              <dd>{state.pending_question_ids.length === 0 ? "none" : state.pending_question_ids.length}</dd>
            </dl>
            {newer.length > 0 ? (
              <Banner tone="warning">
                <p>The scenario changed after this session was saved. Nothing is merged; check these before you go on.</p>
                <ul>
                  {newer.map((item) => (
                    <li key={item.kind}>
                      {kindWords(item.kind)}: version {item.had} then, version {item.now} now
                    </li>
                  ))}
                </ul>
              </Banner>
            ) : null}
            {stage ? (
              <p>
                <Link to={stepPath(scenarioId, stage.slug)}>Resume at {stage.label}</Link>
              </p>
            ) : null}
            <p>
              In the IDE: <code>/sfx-session</code> resume for scenario <code>{scenarioId}</code>.
            </p>
            <details>
              <summary>Technical details</summary>
              <VersionLine name="Session" record={state} />
              <p>Question IDs: {state.pending_question_ids.join(", ") || "none"}</p>
              <p>Resume cursor: {state.resume_cursor ?? "none"}</p>
            </details>
          </>
        );
      }}
    </Ready>
  );
}

function Body() {
  const scenario = useScenario();
  if (!scenario.door.workspace) {
    return <NeedsWorkspace />;
  }
  return (
    <Ready load={scenario} label="the scenario">
      {(data) =>
        data.summary ? (
          <>
            <dl>
              <dt>State</dt>
              <dd>{stateWords(data.summary.state)}</dd>
              <dt>Last step</dt>
              <dd>{data.summary.last_step ?? "not recorded"}</dd>
              <dt>By</dt>
              <dd>
                {who(data.summary.last_actor)}, {when(data.summary.updated_at)}
              </dd>
            </dl>
            <ul className="step-links">
              {["describe", "discover", "understand", "design", "configure"].map((slug) => {
                const step = findStep(slug);
                return step ? (
                  <li key={slug}>
                    <Link to={stepPath(scenario.scenarioId, step.slug)}>Open {step.label}</Link>
                  </li>
                ) : null;
              })}
            </ul>
            <Saved data={data} />
          </>
        ) : (
          <EmptyState title="No such scenario in this workspace">
            <p>
              <Link to={stepPath(scenario.scenarioId, "describe")}>Describe it as a new scenario</Link>
            </p>
          </EmptyState>
        )
      }
    </Ready>
  );
}

export function Resume() {
  const { scenarioId = "" } = useParams();
  return (
    <ScenarioProvider key={scenarioId} scenarioId={scenarioId}>
      <section className="panel">
        <h1>Resume this scenario</h1>
        <p>
          Scenario <ScenarioName />
        </p>
        <Body />
      </section>
    </ScenarioProvider>
  );
}
