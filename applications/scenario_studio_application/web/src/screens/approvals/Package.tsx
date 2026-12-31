// What an approver reads before deciding. Every statement is shown as the service stored it (UXF-R0-02, 06, 10, 25).
import { Banner } from "../../components/Banner";
import { Notices } from "../common-c/Notices";
import { VersionLine } from "../common-c/parts";
import { bindingWords, handlingWords, PreviousRun, RuleGaps, testWords } from "../common-c/rules";
import { NOT_CONFIRMED_MEANS, Origin, sourceOf } from "../common-c/statements";
import { REUSE, statementsOf } from "../design/model";
import { choiceWords, levelWords, provenanceWords, when, who } from "../common-c/words";
import { designApproval, unverifiedApproval, type Reviewed } from "./reads";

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

const LISTS = ["business_rules", "decision_points", "acceptance_criteria", "integrations_required", "actors"];

/** One rule or decision: its words, who said it, what carries it out and which test checks it. */
function Requirement({ reviewed, list, id, text }: { reviewed: Reviewed; list: string; id: string; text: string }) {
  const check = reviewed.pack.rule_checks.find((item) => item.requirement_id === id);
  return (
    <li>
      <strong className="user-text">{text}</strong>{" "}
      <Origin statement={sourceOf(reviewed.sources, list, id)} discovery={reviewed.sources.discovery} />
      <p>
        Carried out by: {check ? bindingWords(check) : "not recorded"}. Checked by:{" "}
        {check ? testWords(check) : "not recorded"}.
      </p>
    </li>
  );
}

/** The main sentence, then every rule and decision, first the ones where no person is asked (UXF-RT-05). */
function Headline({ reviewed }: { reviewed: Reviewed }) {
  const { pack, specification } = reviewed;
  const fixed = pack.business_rules.filter((rule) => rule.deterministic);
  const judged = pack.business_rules.filter((rule) => !rule.deterministic);
  const people = specification.decision_points.filter((point) => point.requires_human_approval);
  const rule = (item: (typeof fixed)[number]) => (
    <Requirement key={item.rule_id} reviewed={reviewed} list="business_rules" id={item.rule_id} text={item.statement} />
  );
  const point = (item: (typeof people)[number]) => (
    <Requirement
      key={item.decision_id}
      reviewed={reviewed}
      list="decision_points"
      id={item.decision_id}
      text={item.description}
    />
  );
  return (
    <section aria-label="What this version does" className="statement-group">
      <h2>What this version is meant to do</h2>
      <p className="user-text">
        <strong>{specification.objective}</strong>
      </p>
      <p className="muted">{NOT_CONFIRMED_MEANS}</p>
      <h3>No person is asked: everything recorded about it</h3>
      {fixed.length + pack.automatic_decision_points.length === 0 ? (
        <p>No fixed rule and no decision without a person is recorded.</p>
      ) : (
        <>
          <p>
            {fixed.length} fixed rule(s) and {pack.automatic_decision_points.length} decision(s). A case is settled
            without a person only by these lines. The record does not say which of them belong to one outcome.
          </p>
          <ul aria-label="No person is asked">
            {fixed.map(rule)}
            {pack.automatic_decision_points.map(point)}
          </ul>
        </>
      )}
      <h3>Rules that are not fixed</h3>
      {judged.length === 0 ? <p>None.</p> : <ul>{judged.map(rule)}</ul>}
      <h3>A person decides</h3>
      {people.length === 0 ? <p>No decision is left to a person.</p> : <ul>{people.map(point)}</ul>}
    </section>
  );
}

const ACTOR_KINDS = { HUMAN: "a person", SYSTEM: "a system", AGENT: "an agent" } as const;

function Frame({ reviewed }: { reviewed: Reviewed }) {
  const { actors, inputs, outputs, non_functional: targets } = reviewed.specification;
  const target = (value: number | null | undefined, unit: string) =>
    value === null || value === undefined ? "no target is set" : `${value} ${unit}`;
  return (
    <section aria-label="Who and what is involved" className="statement-group">
      <h2>Who and what is involved</h2>
      <h3>People and systems</h3>
      <ul>
        {actors.map((item) => (
          <li key={item.actor_id} className="user-text">
            {item.role} ({ACTOR_KINDS[item.kind]})
          </li>
        ))}
      </ul>
      <h3>Inputs</h3>
      <ul>
        {inputs.map((item) => (
          <li key={item.input_id} className="user-text">
            {item.description} (data class: {item.data_classification.toLowerCase()})
          </li>
        ))}
      </ul>
      <h3>Outputs</h3>
      <ul>
        {outputs.map((item) => (
          <li key={item.output_id} className="user-text">
            {item.description}
          </li>
        ))}
      </ul>
      <h3>Volume and speed</h3>
      <p>
        Time to answer: {target(targets.latency_p95_target_ms, "ms for 95 of 100 cases")}. Cases per day:{" "}
        {target(targets.volume_per_day, "")}
      </p>
    </section>
  );
}

function SuccessChecks({ reviewed }: { reviewed: Reviewed }) {
  const { specification, sources } = reviewed;
  return (
    <section aria-label="Success checks" className="statement-group">
      <h2>Success checks</h2>
      <p>The scenario counts as working when all of these are met.</p>
      {specification.acceptance_criteria.length === 0 ? (
        <p>No success check is recorded.</p>
      ) : (
        <ul>
          {specification.acceptance_criteria.map((item) => (
            <li key={item.criterion_id}>
              <span className="user-text">{item.statement}</span>, measured by:{" "}
              <span className="user-text">{item.measured_by}</span>{" "}
              <Origin
                statement={sourceOf(sources, "acceptance_criteria", item.criterion_id)}
                discovery={sources.discovery}
              />
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

const EFFECTS = [
  ["WRITE", "writes: it can change data"],
  ["READ", "reads"],
  ["NONE", "changes nothing and reads nothing outside"],
] as const;

/** What the approval lets the design use; the tools that can change data come first. */
function Parts({ reviewed }: { reviewed: Reviewed }) {
  const { agents, tool_allowlist: tools } = reviewed.blueprint;
  return (
    <section aria-label="Agents and tools" className="statement-group">
      <h2>Agents and tools</h2>
      <h3>Agents</h3>
      {agents.length === 0 ? (
        <p>The design has no agent.</p>
      ) : (
        <ul>
          {agents.map((item) => (
            <li key={item.agent_id}>
              <span className="user-text">{item.role}</span> (<code>{item.agent_id}</code>, stage: {item.lifecycle_state})
            </li>
          ))}
        </ul>
      )}
      <h3>Tools the design may use</h3>
      {tools.length === 0 ? (
        <p>The design may use no tool.</p>
      ) : (
        <ul>
          {EFFECTS.flatMap(([effect, text]) =>
            tools
              .filter((item) => item.side_effect === effect)
              .map((item) => (
                <li key={item.tool_id}>
                  <code>{item.tool_id}</code>: {effect === "WRITE" ? <strong>{text}</strong> : text}
                </li>
              )),
          )}
        </ul>
      )}
    </section>
  );
}

/** Which platform part meets each need and how: an extension or settings are part of what is approved. */
function PlatformParts({ reviewed }: { reviewed: Reviewed }) {
  const statements = statementsOf(reviewed.specification);
  const bindings = reviewed.blueprint.capability_bindings;
  return (
    <section aria-label="Platform parts used" className="statement-group">
      <h2>Platform parts used</h2>
      {bindings.length === 0 ? (
        <p>The design uses no platform part.</p>
      ) : (
        <ul>
          {bindings.map((item) => (
            <li key={item.binding_id}>
              <span className="user-text">{statements.get(item.requirement_id) ?? item.requirement_id}</span>:{" "}
              <code>{item.capability_id}</code>, {REUSE[item.resolution] ?? item.resolution}
              {item.configuration_ref ? (
                <>
                  , settings <code>{item.configuration_ref}</code>
                </>
              ) : item.resolution === "REUSE_WITH_CONFIGURATION" ? (
                ", which settings is not recorded"
              ) : null}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function Unconfirmed({ reviewed }: { reviewed: Reviewed }) {
  const { pack, specification } = reviewed;
  // These lists are named statement by statement, the other parts only as a whole.
  const fields = Object.keys(FIELD_NAMES)
    .filter((name) => !LISTS.includes(name))
    .map((name) => [name, specification.field_provenance[name] ?? "not recorded"] as const)
    .filter(([, source]) => UNCONFIRMED.has(source) || source === "not recorded");
  const statements = pack.unconfirmed_statements;
  const facts = pack.unconfirmed_facts;
  const turns = pack.unconfirmed_turns;
  const known = facts !== null && turns !== null;
  const none = fields.length + statements.length + (facts?.length ?? 0) + (turns?.length ?? 0) === 0;
  return (
    <section aria-label="Not confirmed by anybody" className="statement-group">
      <h2>Not confirmed by anybody</h2>
      {known ? null : (
        <Banner tone="warning">
          The interview record is not stored, so the service cannot say which interview statements are unconfirmed.
        </Banner>
      )}
      {none ? (
        known ? (
          <p>
            For each rule, decision, success check, connection and participant an answer or an edit by a person is
            recorded. The record does not say whether anybody checked them together.
          </p>
        ) : null
      ) : (
        <>
          <p>{NOT_CONFIRMED_MEANS}</p>
          <ul>
            {statements.map((item) => (
              <li key={`${item.list_name} ${item.entry_id}`} className="user-text">
                {fieldName(item.list_name)}: {item.text}
                {item.source === "NOT_RECORDED" ? " (source not recorded)" : ""}
              </li>
            ))}
            {fields.map(([name, source]) => (
              <li key={name}>
                {fieldName(name)}, as a whole ({source === "not recorded" ? "source not recorded" : provenanceWords(source)})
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
        </>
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
        <p>No test plan is recorded for this version, so no success check is shown as tested.</p>
      ) : (
        <>
          <h3>Planned test cases: {plan.test_cases.length}</h3>
          <ul>
            {plan.test_cases.map((item) => (
              <li key={item.test_id} className="user-text">
                {item.kind}: {item.description} - expected: {item.expected_outcome}; a person:{" "}
                {handlingWords(item.expected_handling)}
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
            <li key={item.integration_id}>
              <span className="user-text">{item.purpose}</span>: the scenario {choiceWords(item.direction)}.{" "}
              <Origin
                statement={sourceOf(reviewed.sources, "integrations_required", item.integration_id)}
                discovery={reviewed.sources.discovery}
              />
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
              by reference only:{" "}
              {item.secret_refs.map((secret) => `${secret.name}: ${secret.secret_ref}`).join(", ") || "none"}. Settings:{" "}
              <span className="user-text">
                {Object.entries(item.settings)
                  .map(([name, value]) => `${name}: ${value}`)
                  .join(", ") || "none"}
              </span>
              .
              {item.prod_q_required ? " Needs a production qualification before any live use." : ""}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

const CHANGED_PARTS: Record<string, string> = {
  actor: "People and systems",
  input: "Input",
  output: "Output",
  integration: "Connection needed",
  criterion: "Success check",
  rule: "Business rule",
  decision: "Decision",
};

/** The part of the design a change belongs to, in the words of the summary; a key without words stays as stored. */
function changedPart(section: string, key: string): string {
  const [kind = "", ...id] = key.split(":");
  const words = section === "goal" ? (id.length > 0 ? CHANGED_PARTS[kind] : FIELD_NAMES[key]) : undefined;
  return words ? [words, id.join(":")].join(" ").trim() : `${section} ${key}`;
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
                {change.change} {changedPart(change.section, change.key)}: {change.before ?? "nothing"} {"->"}{" "}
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
