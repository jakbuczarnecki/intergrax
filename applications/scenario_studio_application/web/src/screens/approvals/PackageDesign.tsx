import { Banner } from "../../components/Banner";
import { NOT_CONFIRMED_MEANS } from "../shared/statements";
import { REUSE, statementsOf } from "../design/model";
import { provenanceWords } from "../shared/words";
import { type Reviewed } from "./reads";
import { UNCONFIRMED, FIELD_NAMES, fieldName, LISTS } from "./PackageIntent";

const EFFECTS = [
  ["WRITE", "writes: it can change data"],
  ["READ", "reads"],
  ["NONE", "changes nothing and reads nothing outside"],
] as const;

/** What the approval lets the design use; the tools that can change data come first. */
export function Parts({ reviewed }: { reviewed: Reviewed }) {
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
export function PlatformParts({ reviewed }: { reviewed: Reviewed }) {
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

export function Unconfirmed({ reviewed }: { reviewed: Reviewed }) {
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
