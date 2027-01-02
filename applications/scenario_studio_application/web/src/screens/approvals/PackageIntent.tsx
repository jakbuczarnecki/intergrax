import { useRuleWords } from "../shared/rules";
import { Origin, sourceOf } from "../shared/statements";
import { useParts } from "../shared/summaryParts";
import { useWords } from "../shared/words";
import { type Reviewed } from "./reads";
import { approvalPackageTexts } from "../../language/catalog/screens/approvalPackage";
import { statementTexts } from "../../language/catalog/statements";
import { useTexts } from "../../language/context";

/** One rule or decision: its words, who said it, what carries it out and which test checks it. */
function Requirement({ reviewed, list, id, text }: { reviewed: Reviewed; list: string; id: string; text: string }) {
  const check = reviewed.pack.rule_checks.find((item) => item.requirement_id === id);
  const t = useTexts(approvalPackageTexts);
  const { bindingWords, testWords } = useRuleWords();
  return (
    <li>
      <strong className="user-text">{text}</strong>{" "}
      <Origin statement={sourceOf(reviewed.sources, list, id)} discovery={reviewed.sources.discovery} />
      <p>
        {t.carriedAndChecked(
          check ? bindingWords(check) : t.notRecorded,
          check ? testWords(check) : t.notRecorded,
        )}
      </p>
    </li>
  );
}

/** The main sentence, then every rule and decision, first the ones where no person is asked (UXF-RT-05). */
export function Headline({ reviewed }: { reviewed: Reviewed }) {
  const { pack, specification } = reviewed;
  const t = useTexts(approvalPackageTexts);
  const { notConfirmedMeans } = useTexts(statementTexts);
  const fixed =pack.business_rules.filter((rule) => rule.deterministic);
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
    <section aria-label={t.doesRegion} className="statement-group">
      <h2>{t.doesHeading}</h2>
      <p className="user-text">
        <strong>{specification.objective}</strong>
      </p>
      <p className="muted">{notConfirmedMeans}</p>
      <h3>{t.noPerson}</h3>
      {fixed.length + pack.automatic_decision_points.length === 0 ? (
        <p>{t.noFixed}</p>
      ) : (
        <>
          <p>{t.settledBy(fixed.length, pack.automatic_decision_points.length)}</p>
          <ul aria-label={t.noPersonList}>
            {fixed.map(rule)}
            {pack.automatic_decision_points.map(point)}
          </ul>
        </>
      )}
      <h3>{t.notFixed}</h3>
      {judged.length === 0 ? <p>{t.noneSentence}</p> : <ul>{judged.map(rule)}</ul>}
      <h3>{t.personDecides}</h3>
      {people.length === 0 ? <p>{t.noPersonDecision}</p> : <ul>{people.map(point)}</ul>}
    </section>
  );
}

export function Frame({ reviewed }: { reviewed: Reviewed }) {
  const { actors, inputs, outputs, non_functional: targets } = reviewed.specification;
  const t = useTexts(approvalPackageTexts);
  const { choiceWords } = useWords();
  const { PART } = useParts();
  const target = (value: number | null | undefined, say: (value: number) => string) =>
    value === null || value === undefined ? t.noTarget : say(value);
  return (
    <section aria-label={t.whoAndWhat} className="statement-group">
      <h2>{t.whoAndWhat}</h2>
      <h3>{PART.actors}</h3>
      <ul>
        {actors.map((item) => (
          <li key={item.actor_id} className="user-text">
            {item.role} ({choiceWords(item.kind)})
          </li>
        ))}
      </ul>
      <h3>{PART.inputs}</h3>
      <ul>
        {inputs.map((item) => (
          <li key={item.input_id} className="user-text">
            {item.description} {t.dataClass(t.classification[item.data_classification])}
          </li>
        ))}
      </ul>
      <h3>{PART.outputs}</h3>
      <ul>
        {outputs.map((item) => (
          <li key={item.output_id} className="user-text">
            {item.description}
          </li>
        ))}
      </ul>
      <h3>{PART.non_functional}</h3>
      <p>
        {t.timeToAnswer(
          target(targets.latency_p95_target_ms, t.latencyTarget),
          target(targets.volume_per_day, t.volumeTarget),
        )}
      </p>
    </section>
  );
}

export function SuccessChecks({ reviewed }: { reviewed: Reviewed }) {
  const { specification, sources } = reviewed;
  const t = useTexts(approvalPackageTexts);
  const { PART } = useParts();
  return (
    <section aria-label={PART.acceptance_criteria} className="statement-group">
      <h2>{PART.acceptance_criteria}</h2>
      <p>{t.worksWhen}</p>
      {specification.acceptance_criteria.length === 0 ? (
        <p>{t.noSuccessCheck}</p>
      ) : (
        <ul>
          {specification.acceptance_criteria.map((item) => (
            <li key={item.criterion_id}>
              <span className="user-text">{item.statement}</span>
              {t.measuredBy}{" "}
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
