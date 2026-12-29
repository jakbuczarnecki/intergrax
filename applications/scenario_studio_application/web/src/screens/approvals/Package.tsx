// What an approver reads before deciding. Every statement is shown as the service stored it (UXF-R0-02, 06, 10, 25).
import { Banner } from "../../components/Banner";
import type { Specification } from "../common-c/types";
import { VersionLine } from "../common-c/parts";
import { levelWords, provenanceWords, when, who } from "../common-c/words";
import { designApproval, type Reviewed } from "./reads";

const UNCONFIRMED = new Set(["INFERRED", "DEFAULT"]);

const FIELD_NAMES: Record<string, string> = {
  title: "Title",
  objective: "Objective",
  actors: "People and systems",
  inputs: "Inputs",
  outputs: "Outputs",
  business_rules: "Business rules",
  decision_points: "Decisions",
  integrations_required: "Connections needed",
  non_functional: "Volume and speed",
  acceptance_criteria: "Success checks",
  authority_level_requested: "Requested level",
};

const fieldName = (name: string) => FIELD_NAMES[name] ?? name;

/** The main sentence, and right beside it every rule and every outcome that needs no person. */
function Headline({ reviewed }: { reviewed: Reviewed }) {
  const { pack, specification } = reviewed;
  const rulesSource = specification.field_provenance["business_rules"] ?? "";
  const unconfirmedRules = UNCONFIRMED.has(rulesSource);
  return (
    <section aria-label="What this version does" className="statement-group">
      <h2>What this version does</h2>
      <p className="user-text">
        <strong>{specification.objective}</strong>
      </p>
      <h3>
        What must agree: {pack.business_rules.length} rule(s)
        {unconfirmedRules ? ` - ${provenanceWords(rulesSource)}, nobody confirmed them` : ""}
      </h3>
      {pack.business_rules.length === 0 ? (
        <p>The design states no business rule.</p>
      ) : (
        <ul aria-label="What must agree">
          {pack.business_rules.map((rule) => (
            <li key={rule.rule_id}>
              <strong>{rule.deterministic ? "Applied without a person:" : "Judged case by case:"}</strong>{" "}
              <span className="user-text">{rule.statement}</span>
              {unconfirmedRules ? <em> (not confirmed)</em> : null}
            </li>
          ))}
        </ul>
      )}
      <h3>Automatic outcomes: no person is asked</h3>
      {pack.automatic_decision_points.length === 0 ? (
        <p>No decision point runs without a person. Rules marked "Applied without a person" still do.</p>
      ) : (
        <ul>
          {pack.automatic_decision_points.map((point) => (
            <li key={point.decision_id} className="user-text">
              {point.description}
            </li>
          ))}
        </ul>
      )}
      <h3>A person decides</h3>
      <People specification={specification} />
    </section>
  );
}

function People({ specification }: { specification: Specification }) {
  const points = specification.decision_points.filter((point) => point.requires_human_approval);
  return points.length === 0 ? (
    <p>No decision is left to a person.</p>
  ) : (
    <ul>
      {points.map((point) => (
        <li key={point.decision_id} className="user-text">
          {point.description}
        </li>
      ))}
    </ul>
  );
}

function Unconfirmed({ reviewed }: { reviewed: Reviewed }) {
  const { pack, specification } = reviewed;
  const fields = Object.entries(specification.field_provenance).filter(([, source]) => UNCONFIRMED.has(source));
  const facts = pack.unconfirmed_facts;
  const turns = pack.unconfirmed_turns;
  const none = fields.length + (facts?.length ?? 0) + (turns?.length ?? 0) === 0;
  return (
    <section aria-label="Not confirmed by anybody" className="statement-group">
      <h2>Not confirmed by anybody</h2>
      {facts === null || turns === null ? (
        <Banner tone="warning">
          The interview record is not stored, so the service cannot say which interview statements are unconfirmed.
        </Banner>
      ) : null}
      {none ? (
        facts === null || turns === null ? null : (
          <p>The service marks no statement as unconfirmed.</p>
        )
      ) : (
        <ul>
          {fields.map(([name, source]) => (
            <li key={name}>
              {fieldName(name)} ({provenanceWords(source)})
            </li>
          ))}
          {facts?.map((fact) => (
            <li key={fact.fact_id} className="user-text">
              Assumption: {fact.statement}
            </li>
          ))}
          {turns?.map((turn) => (
            <li key={turn.turn_index} className="user-text">
              Question: {turn.question_text} - answer not confirmed ({turn.answer_kind}): {turn.answer_text_untrusted}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function Tests({ reviewed }: { reviewed: Reviewed }) {
  const { pack, specification } = reviewed;
  const plan = pack.test_plan;
  const covered = new Set(plan?.test_cases.flatMap((item) => item.acceptance_criterion_ids));
  const uncovered = specification.acceptance_criteria.filter((item) => !covered.has(item.criterion_id));
  const verdict = pack.last_verdict;
  const failed = verdict?.criteria.filter((item) => item.result !== "PASS") ?? [];
  const statement = (id: string) =>
    specification.acceptance_criteria.find((item) => item.criterion_id === id)?.statement ?? id;
  return (
    <section aria-label="Tests" className="statement-group">
      <h2>Tests</h2>
      {plan === null ? (
        <p>No test plan is recorded for this version, so no rule and no success check is shown as tested.</p>
      ) : (
        <>
          <h3>Planned test cases: {plan.test_cases.length}</h3>
          <ul>
            {plan.test_cases.map((item) => (
              <li key={item.test_id} className="user-text">
                {item.kind}: {item.description} - expected: {item.expected_outcome}
              </li>
            ))}
          </ul>
          <h3>What no test covers</h3>
          {uncovered.length === 0 ? (
            <p>Every success check is named by at least one test case.</p>
          ) : (
            <ul>
              {uncovered.map((item) => (
                <li key={item.criterion_id} className="user-text">
                  No test case: {item.statement}
                </li>
              ))}
            </ul>
          )}
          <p className="muted">
            The test plan links test cases to success checks only. It does not say which rule or decision a case
            exercises.
          </p>
        </>
      )}
      <h3>Last test result</h3>
      {verdict === null ? (
        <p>No test result is recorded for this version.</p>
      ) : (
        <>
          <p>
            Run <code>{verdict.run_id}</code>: {verdict.overall}
          </p>
          {failed.length === 0 ? (
            <p>No success check of this run failed or stayed open.</p>
          ) : (
            <ul>
              {failed.map((item) => (
                <li key={item.criterion_id} className="user-text">
                  {item.result}: {statement(item.criterion_id)}
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </section>
  );
}

function Connections({ reviewed }: { reviewed: Reviewed }) {
  const { required_integrations: required, integration_plan: plan } = reviewed.pack;
  return (
    <section aria-label="Connections" className="statement-group">
      <h2>Connections</h2>
      {required.length === 0 ? (
        <p>The design needs no connection.</p>
      ) : (
        <ul>
          {required.map((item) => (
            <li key={item.integration_id} className="user-text">
              {item.direction}: {item.purpose}
            </li>
          ))}
        </ul>
      )}
      {plan === null ? (
        <p>No connection settings are recorded for this version.</p>
      ) : (
        <ul>
          {plan.integrations.map((item) => (
            <li key={item.integration_id}>
              {item.adapter_ref} ({item.kind}). Network:{" "}
              {item.network_egress.mode === "DENY_ALL" ? "no access" : item.network_egress.allowlist.join(", ")}. Secrets
              by reference only: {item.secret_refs.map((secret) => secret.secret_ref).join(", ") || "none"}.
              {item.prod_q_required ? " Needs a production qualification before any live use." : ""}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function Changes({ reviewed }: { reviewed: Reviewed }) {
  const { pack, diff } = reviewed;
  return (
    <section aria-label="Changes since the last approval" className="statement-group">
      <h2>Changes since the last approval</h2>
      {!pack.previous_approved_ref || !diff ? (
        <p>No earlier version of this design was approved.</p>
      ) : diff.changes.length === 0 ? (
        <p>No change since approved version {pack.previous_approved_ref.version}.</p>
      ) : (
        <>
          <p>Compared with approved version {pack.previous_approved_ref.version}:</p>
          <ul>
            {diff.changes.map((change) => (
              <li key={`${change.section} ${change.key}`} className="user-text">
                {change.change} {change.section} {change.key}: {change.before ?? "nothing"} {"->"}{" "}
                {change.after ?? "nothing"}
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}

/** The final decision on this version, when one exists. */
export function Outcome({ reviewed }: { reviewed: Reviewed }) {
  const { pack } = reviewed;
  const approval = designApproval(pack);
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
      <Headline reviewed={reviewed} />
      <p>
        <strong>Requested: {levelWords(pack.authority_level)}, for this version only.</strong> Sandbox only: an approval
        does not allow any production use. The service records no expiry date and has no withdrawal of an approval.
      </p>
      <Unconfirmed reviewed={reviewed} />
      <Tests reviewed={reviewed} />
      <Connections reviewed={reviewed} />
      <Changes reviewed={reviewed} />
      <section aria-label="Who may decide" className="statement-group">
        <h2>Who may decide</h2>
        <p>
          A person with approval rights in this workspace who wrote no part of this version. The service checks both and
          does not name the people who have the right.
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
