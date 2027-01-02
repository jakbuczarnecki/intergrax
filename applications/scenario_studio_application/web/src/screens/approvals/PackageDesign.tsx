import { Banner } from "../../components/Banner";
import { useDesignWords } from "../shared/designWords";
import { ENTRY_ID, PART_NAMES, UNCONFIRMED, useParts } from "../shared/summaryParts";
import { useWords } from "../shared/words";
import { type Reviewed } from "./reads";
import { approvalPackageTexts } from "../../language/catalog/screens/approvalPackage";
import { statementTexts } from "../../language/catalog/statements";
import { useTexts } from "../../language/context";

/** What the approval lets the design use; the tools that can change data come first. */
export function Parts({ reviewed }: { reviewed: Reviewed }) {
  const { agents, tool_allowlist: tools } = reviewed.blueprint;
  const t = useTexts(approvalPackageTexts);
  const { words } = useWords();
  const { EFFECT } = useDesignWords();
  return (
    <section aria-label={t.agentsAndTools} className="statement-group">
      <h2>{t.agentsAndTools}</h2>
      <h3>{t.agents}</h3>
      {agents.length === 0 ? (
        <p>{t.noAgent}</p>
      ) : (
        <ul>
          {agents.map((item) => (
            <li key={item.agent_id}>
              <span className="user-text">{item.role}</span> (<code>{item.agent_id}</code>, {t.stage} {words(item.lifecycle_state).toLowerCase()})
            </li>
          ))}
        </ul>
      )}
      <h3>{t.tools}</h3>
      {tools.length === 0 ? (
        <p>{t.noTool}</p>
      ) : (
        <ul>
          {[...EFFECT].reverse().flatMap(([effect, text]) =>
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
export function PlatformParts({ reviewed }: { reviewed: Reviewed }) {
  const t = useTexts(approvalPackageTexts);
  const { REUSE, statementsOf } = useDesignWords();
  const statements = statementsOf(reviewed.specification);
  const bindings = reviewed.blueprint.capability_bindings;
  return (
    <section aria-label={t.platform} className="statement-group">
      <h2>{t.platform}</h2>
      {bindings.length === 0 ? (
        <p>{t.noPlatform}</p>
      ) : (
        <ul>
          {bindings.map((item) => (
            <li key={item.binding_id}>
              <span className="user-text">{statements.get(item.requirement_id) ?? item.requirement_id}</span>:{" "}
              <code>{item.capability_id}</code>, {REUSE[item.resolution] ?? item.resolution}
              {item.configuration_ref ? (
                <>
                  {t.settings} <code>{item.configuration_ref}</code>
                </>
              ) : item.resolution === "REUSE_WITH_CONFIGURATION" ? (
                t.settingsNotRecorded
              ) : null}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

export function Unconfirmed({ reviewed }: { reviewed: Reviewed }) {
  const { pack, specification } = reviewed;
  const t = useTexts(approvalPackageTexts);
  const { notConfirmedMeans } = useTexts(statementTexts);
  const { answerKindWords, provenanceWords } = useWords();
  const { partName } = useParts();
  // These lists are named statement by statement, the other parts only as a whole.
  const fields = PART_NAMES.filter((name) => !ENTRY_ID[name])
    .map((name) => [name, specification.field_provenance[name] ?? "NOT_RECORDED"] as const)
    .filter(([, source]) => UNCONFIRMED.has(source) || source === "NOT_RECORDED");
  const statements = pack.unconfirmed_statements;
  const facts = pack.unconfirmed_facts;
  const turns = pack.unconfirmed_turns;
  const known = facts !== null && turns !== null;
  const none = fields.length + statements.length + (facts?.length ?? 0) + (turns?.length ?? 0) === 0;
  return (
    <section aria-label={t.unconfirmedHeading} className="statement-group">
      <h2>{t.unconfirmedHeading}</h2>
      {known ? null : <Banner tone="warning">{t.noInterview}</Banner>}
      {none ? (
        known ? (
          <p>{t.allRecorded}</p>
        ) : null
      ) : (
        <>
          <p>{notConfirmedMeans}</p>
          <ul>
            {statements.map((item) => (
              <li key={`${item.list_name} ${item.entry_id}`} className="user-text">
                {partName(item.list_name)}: {item.text}
                {item.source === "NOT_RECORDED" ? ` (${t.sourceNotRecorded})` : ""}
              </li>
            ))}
            {fields.map(([name, source]) => (
              <li key={name}>
                {t.asAWhole(partName(name), source === "NOT_RECORDED" ? t.sourceNotRecorded : provenanceWords(source))}
              </li>
            ))}
            {facts?.map((fact) => (
              <li key={fact.fact_id} className="user-text">
                {t.assumption(fact.statement)}
              </li>
            ))}
            {turns?.map((turn) => (
              <li key={turn.turn_index} className="user-text">
                {t.question(turn.question_text, answerKindWords(turn.answer_kind), turn.answer_text_untrusted ?? "")}
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}
