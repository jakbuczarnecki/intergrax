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
import { NeedsWorkspace, Load, VersionLine } from "../shared/parts";
import { ScenarioProvider, useScenario, type ScenarioData } from "../shared/scenario";
import type { SessionState } from "../shared/types";
import { useLatest } from "../shared/hooks";
import { kindWords, stateWords, when, who, words } from "../shared/words";
import { ServerCode } from "../shared/ServerCode";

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

  return (
    <Load retry={false} state={session} label="the saved session">
      {(state) => {
        if (!state) {
          return (
            <p>
              No session was saved for this scenario. Studio cannot save one yet; open a step above. An IDE over MCP
              or the API can save a session.
            </p>
          );
        }
        const stage = findStep(state.current_stage.toLowerCase());
        const newer = changes(state, data);
        return (
          <>
            <h2>Saved session</h2>
            <DescriptionList>
              <Term name="Step">{stage?.label ?? state.current_stage}</Term>
              <Term name="Saved">
                {when(state.created_at)} by {who(state.created_by)}, from {words(state.door)}
              </Term>
              <Term name="Open questions">
                {state.pending_question_ids.length === 0 ? "none" : state.pending_question_ids.length}
              </Term>
            </DescriptionList>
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
            <Tech>
              <VersionLine name="Session" record={state} />
              <p>Question IDs: {state.pending_question_ids.join(", ") || "none"}</p>
              <p>Resume cursor: {state.resume_cursor ?? "none"}</p>
            </Tech>
          </>
        );
      }}
    </Load>
  );
}

function Body() {
  const scenario = useScenario();
  if (!scenario.door.workspace) {
    return <NeedsWorkspace />;
  }
  return (
    <Load retry={false} state={scenario} label="the scenario">
      {(data) =>
        data.summary ? (
          <>
            <DescriptionList>
              <Term name="State">{stateWords(data.summary.state)}</Term>
              <Term name="Last step">{data.summary.last_step ? <ServerCode value={data.summary.last_step} /> : "not recorded"}</Term>
              <Term name="By">
                {who(data.summary.last_actor)}, {when(data.summary.updated_at)}
              </Term>
            </DescriptionList>
            <ul className="step-links">
              {STEPS.map((step) => (
                <li key={step.slug}>
                  <Link to={stepPath(scenario.scenarioId, step.slug)}>Open {step.label}</Link>
                </li>
              ))}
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
    </Load>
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
