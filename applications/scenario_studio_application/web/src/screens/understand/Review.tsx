import { Link } from "react-router";
import { stepPath } from "../shared/steps";
import { NOT_CONFIRMED_MEANS, type Sources } from "../shared/statements";
import { ENTRY_ID, UNCONFIRMED } from "../shared/summaryParts";
import type { Discovery, Specification } from "../shared/types";
import { provenanceWords } from "../shared/words";
import { FIELDS, type FieldShape } from "./fields";

export function Automatic({ specification }: { specification: Specification }) {
  const rules = specification.business_rules.filter((rule) => rule.deterministic);
  const decisions = specification.decision_points.filter((point) => !point.requires_human_approval);
  return (
    <section aria-label="Automatic decisions" className="statement-group">
      <h2>Automatic decisions: no person is asked</h2>
      {rules.length + decisions.length === 0 ? (
        <p>The summary lists no rule or decision without a person.</p>
      ) : (
        <ul>
          {rules.map((rule) => (
            <li key={rule.rule_id}>
              <strong>Stated as a fixed rule:</strong> <span className="user-text">{rule.statement}</span>
            </li>
          ))}
          {decisions.map((point) => (
            <li key={point.decision_id}>
              <strong>Stated as a decision without a person:</strong> <span className="user-text">{point.description}</span>
            </li>
          ))}
        </ul>
      )}
      <p className="muted">
        This is what the summary says, not what is already applied: a rule has an effect only when the design names a part
        that carries it out. The approval package lists the rules without one. A rule may approve or reject a case. The
        summary does not record the outcome separately, so read each rule. To
        send a case to a person, correct the rule or add a decision that a person approves.
      </p>
    </section>
  );
}

export function Unconfirmed({
  specification,
  discovery,
  sources,
}: {
  specification: Specification;
  discovery: Discovery | null;
  sources: Sources | null;
}) {
  const word = (field: FieldShape) => {
    const source = specification.field_provenance[field.name];
    return source ? provenanceWords(source) : "source not recorded";
  };
  const fields = FIELDS.filter((field) => {
    const source = specification.field_provenance[field.name];
    return !ENTRY_ID[field.name] && (!source || UNCONFIRMED.has(source));
  });
  const statements = sources?.statements.filter((item) => item.source !== "ANSWERED") ?? [];
  const assumptions = discovery?.inferred_facts.filter((fact) => fact.source === "INFERRED") ?? [];
  const count = fields.length + statements.length + assumptions.length;
  return (
    <section aria-label="Before you continue" className="statement-group">
      <h2>Before you continue</h2>
      {!sources ? (
        <p>The source of each statement of this version is not read yet.</p>
      ) : count === 0 ? (
        <p>
          For each rule, decision, success check, connected system and participant an answer or an edit by a person is
          recorded.
        </p>
      ) : (
        <>
          <p>Still not confirmed. {NOT_CONFIRMED_MEANS}</p>
          <ul>
            {statements.map((item) => (
              <li key={`${item.list_name} ${item.entry_id}`} className="user-text">
                {item.text}
                {item.source === "NOT_RECORDED" ? " (source not recorded)" : ""}
              </li>
            ))}
            {fields.map((field) => (
              <li key={field.name}>
                {field.label}, as a whole ({word(field)})
              </li>
            ))}
            {assumptions.map((fact) => (
              <li key={fact.fact_id} className="user-text">
                Assumption: {fact.statement}
              </li>
            ))}
          </ul>
          <p>
            If you continue, these stay marked as they are in version {specification.version} and the design is made from
            them. Continuing does not confirm anything. Assumptions from the interview are not written into the summary.{" "}
            <Link to={stepPath(specification.scenario_id, "discover")}>
              Confirm or correct an assumption in the interview
            </Link>
          </p>
        </>
      )}
      <p>
        <Link to={stepPath(specification.scenario_id, "design")}>
          Continue to Design with version {specification.version}
          {sources && count > 0 ? `, ${count} not confirmed` : ""}
        </Link>
      </p>
    </section>
  );
}
