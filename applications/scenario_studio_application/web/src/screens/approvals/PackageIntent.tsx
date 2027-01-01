import { bindingWords, testWords } from "../shared/rules";
import { NOT_CONFIRMED_MEANS, Origin, sourceOf } from "../shared/statements";
import { type Reviewed } from "./reads";

export const UNCONFIRMED = new Set(["INFERRED", "DEFAULT"]);

export const FIELD_NAMES: Record<string, string> = {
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

export const fieldName = (name: string) => FIELD_NAMES[name] ?? name;

export const LISTS = ["business_rules", "decision_points", "acceptance_criteria", "integrations_required", "actors"];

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
export function Headline({ reviewed }: { reviewed: Reviewed }) {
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

export function Frame({ reviewed }: { reviewed: Reviewed }) {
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

export function SuccessChecks({ reviewed }: { reviewed: Reviewed }) {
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
