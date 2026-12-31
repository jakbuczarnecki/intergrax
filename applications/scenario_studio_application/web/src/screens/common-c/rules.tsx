// What carries out a rule or a decision, and which test checks it, as the service recorded both.
import type { components } from "../../api/schema.gen";
import { Banner } from "../../components/Banner";
import { words } from "../shared/words";
import { when } from "./words";

type Schemas = components["schemas"];
export type RuleCheck = Schemas["RuleCheck"];

const NOUN: Record<RuleCheck["kind"], string> = {
  BUSINESS_RULE: "rule",
  DECISION_POINT: "decision",
  OUTPUT: "output",
  INPUT: "input",
  INTEGRATION: "connected system",
  RESPONSE_TIME: "response time target",
  VOLUME: "expected volume",
  ACTOR: "person or system",
};
const noun = (rule: RuleCheck) => NOUN[rule.kind];
const NOT_RECORDED = "The design does not record what carries these out";

/** What a test case is expected to show, as its author stated it (UXF-RT-09). */
export function handlingWords(value: Schemas["TestCase"]["expected_handling"]): string {
  if (!value) {
    return "not stated";
  }
  return {
    DECIDED_WITHOUT_PERSON: "decided without a person",
    SENT_TO_PERSON: "sent to a person",
    REFUSED: "refused",
  }[value];
}

/** How an existing part is used; an extension is new code too, so it is never named as ready. */
const REUSED: Record<string, string> = {
  REUSE_AS_IS: "as it is",
  REUSE_WITH_CONFIGURATION: "with settings",
  EXTEND: "to be extended with new code",
};

/** In words, what carries out one rule or decision. */
export function bindingWords(rule: RuleCheck): string {
  if (rule.binding_status === "NOT_RECORDED_BY_DESIGN") {
    return "the design does not record what carries this out";
  }
  if (rule.binding_status === "NOT_BOUND_YET") {
    return `nothing carries out this ${noun(rule)} yet`;
  }
  const part = rule.capability_id ?? "part not recorded";
  if (rule.binding_status !== "REUSE") {
    return `planned as new code (${part}), to be written`;
  }
  return `existing part ${part}, ${REUSED[rule.reuse_class ?? ""] ?? "how it is used is not recorded"}`;
}

export function testWords(rule: RuleCheck): string {
  return rule.test_ids.length === 0 ? "no test case is linked" : `test cases ${rule.test_ids.join(", ")}`;
}

function Gap({ rules, says }: { rules: readonly RuleCheck[]; says: (rule: RuleCheck) => string }) {
  return (
    <ul>
      {rules.map((rule) => (
        <li key={`${rule.kind} ${rule.requirement_id}`} className="user-text">
          <strong>{rule.text}</strong> - {says(rule)}
        </li>
      ))}
    </ul>
  );
}

/**
 * Every statement that nothing carries out or no test checks, in words (UXF-RT-01, UXF-RT-22).
 * What holds for all of them alike is said once.
 */
export function RuleGaps({
  checks,
  hasDesign,
  hasPlan,
}: {
  checks: readonly RuleCheck[];
  hasDesign: boolean;
  hasPlan: boolean;
}) {
  if (checks.length === 0) {
    return <p>No statement is listed.</p>;
  }
  // Statements the contracts cannot link are listed once, neither as failed nor as covered.
  const unrecorded = checks.filter((rule) => rule.binding_status === "NOT_RECORDED_BY_DESIGN");
  const linkable = checks.filter((rule) => rule.binding_status !== "NOT_RECORDED_BY_DESIGN");
  const unbound = linkable.filter((rule) => rule.binding_status === "NOT_BOUND_YET");
  const untested = linkable.filter((rule) => rule.test_ids.length === 0);
  const allUntested = untested.length === linkable.length;
  return (
    <section aria-label="Rules without a part or a test" className="statement-group">
      {unrecorded.length === 0 ? null : (
        <Banner tone="warning">
          <p>{NOT_RECORDED}:</p>
          <ul>
            {unrecorded.map((rule) => (
              <li key={`${rule.kind} ${rule.requirement_id}`} className="user-text">
                <strong>{rule.text}</strong>
              </li>
            ))}
          </ul>
        </Banner>
      )}
      {unbound.length === 0 ? (
        <p>For every other statement the design names a part that is to carry it out.</p>
      ) : !hasDesign ? (
        <>
          <p>There is no design yet, so nothing carries out any of these yet:</p>
          <Gap rules={unbound} says={bindingWords} />
        </>
      ) : (
        <Banner tone="danger">
          <p>What is written here and has no effect as the design stands:</p>
          <Gap rules={unbound} says={bindingWords} />
        </Banner>
      )}
      {untested.length === 0 ? (
        <p>Every one of them is linked to at least one test case.</p>
      ) : !hasPlan && allUntested ? (
        <Banner tone="warning">
          The test cases are written after approval, so no statement is checked by a test yet.
        </Banner>
      ) : (
        <Banner tone="warning">
          <p>The test cases leave these unchecked:</p>
          <Gap rules={untested} says={testWords} />
        </Banner>
      )}
    </section>
  );
}

/** Known failures travel with a new version, so nobody inherits one unawares (UXF-RT-06). */
export function PreviousRun({ run }: { run: Schemas["PreviousRunFailures"] | null }) {
  if (!run) {
    return <p>No earlier run is recorded, so no known failure is listed.</p>;
  }
  const name = `the last run (${when(run.finished_at)}, ${
    run.blueprint_version === null ? "design version not recorded" : `design version ${run.blueprint_version}`
  })`;
  return run.cases.length === 0 ? (
    <p>The record of {name} lists no failed case.</p>
  ) : (
    <Banner tone="warning">
      <p>These cases did not pass in {name}. Nothing here says that they are fixed:</p>
      <ul>
        {run.cases.map((item) => (
          <li key={item.test_id}>
            Case <code>{item.test_id}</code>: {words(item.outcome).toLowerCase()}
          </li>
        ))}
      </ul>
    </Banner>
  );
}
