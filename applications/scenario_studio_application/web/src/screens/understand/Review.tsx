import { Link } from "react-router";
import { stepPath } from "../shared/steps";
import { type Sources } from "../shared/statements";
import { ENTRY_ID, UNCONFIRMED } from "../shared/summaryParts";
import type { Discovery, Specification } from "../shared/types";
import { useWords } from "../shared/words";
import { useFields, type FieldShape } from "./fields";
import { statementTexts } from "../../language/catalog/statements";
import { understandScreenTexts } from "../../language/catalog/screens/understand";
import { useTexts } from "../../language/context";

export function Automatic({ specification }: { specification: Specification }) {
  const rules = specification.business_rules.filter((rule) => rule.deterministic);
  const decisions = specification.decision_points.filter((point) => !point.requires_human_approval);
  const t = useTexts(understandScreenTexts).automatic;
  return (
    <section aria-label={t.region} className="statement-group">
      <h2>{t.title}</h2>
      {rules.length + decisions.length === 0 ? (
        <p>{t.none}</p>
      ) : (
        <ul>
          {rules.map((rule) => (
            <li key={rule.rule_id}>
              <strong>{t.fixedRule}</strong> <span className="user-text">{rule.statement}</span>
            </li>
          ))}
          {decisions.map((point) => (
            <li key={point.decision_id}>
              <strong>{t.noPerson}</strong> <span className="user-text">{point.description}</span>
            </li>
          ))}
        </ul>
      )}
      <p className="muted">{t.note}</p>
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
  const t = useTexts(understandScreenTexts).before;
  const statementWords = useTexts(statementTexts);
  const { provenanceWords } = useWords();
  const FIELDS = useFields();
  const word = (field: FieldShape) => {
    const source = specification.field_provenance[field.name];
    return source ? provenanceWords(source) : t.sourceWord;
  };
  const fields = FIELDS.filter((field) => {
    const source = specification.field_provenance[field.name];
    return !ENTRY_ID[field.name] && (!source || UNCONFIRMED.has(source));
  });
  const statements = sources?.statements.filter((item) => item.source !== "ANSWERED") ?? [];
  const assumptions = discovery?.inferred_facts.filter((fact) => fact.source === "INFERRED") ?? [];
  const count = fields.length + statements.length + assumptions.length;
  return (
    <section aria-label={t.title} className="statement-group">
      <h2>{t.title}</h2>
      {!sources ? (
        <p>{t.sourceNotRead}</p>
      ) : count === 0 ? (
        <p>{t.allRecorded}</p>
      ) : (
        <>
          <p>
            {t.stillNot} {statementWords.notConfirmedMeans}
          </p>
          <ul>
            {statements.map((item) => (
              <li key={`${item.list_name} ${item.entry_id}`} className="user-text">
                {item.text}
                {item.source === "NOT_RECORDED" ? t.noSource : ""}
              </li>
            ))}
            {fields.map((field) => (
              <li key={field.name}>
                {t.asWhole(field.label, word(field))}
              </li>
            ))}
            {assumptions.map((fact) => (
              <li key={fact.fact_id} className="user-text">
                {t.assumption(fact.statement)}
              </li>
            ))}
          </ul>
          <p>
            {t.ifContinue(specification.version)}{" "}
            <Link to={stepPath(specification.scenario_id, "discover")}>
              {t.confirmAssumption}
            </Link>
          </p>
        </>
      )}
      <p>
        <Link to={stepPath(specification.scenario_id, "design")}>
          {t.proceed(specification.version)}
          {sources && count > 0 ? t.notConfirmed(count) : ""}
        </Link>
      </p>
    </section>
  );
}
