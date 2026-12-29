// What carries out a rule or a decision, and which test checks it, as the service recorded both.
import type { components } from "../../api/schema.gen";
import { Banner } from "../../components/Banner";
import { words } from "../shared/words";
import { when } from "./words";

type Schemas = components["schemas"];
export type RuleCheck = Schemas["RuleCheck"];

const noun = (rule: RuleCheck) => (rule.kind === "BUSINESS_RULE" ? "rule" : "decision");

/** In words, what carries out one rule or decision. */
export function bindingWords(rule: RuleCheck): string {
  if (rule.binding_status === "NOT_BOUND_YET") {
    return `nothing carries out this ${noun(rule)} yet`;
  }
  const part = rule.capability_id ?? "part not recorded";
  return rule.binding_status === "REUSE" ? `existing part ${part}` : `planned as new code (${part}), to be written`;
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
 * Every rule and decision that nothing carries out or no test checks, in words (UXF-RT-01).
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
    return <p>No business rule and no decision is stated.</p>;
  }
  const unbound = checks.filter((rule) => rule.binding_status === "NOT_BOUND_YET");
  const untested = checks.filter((rule) => rule.test_ids.length === 0);
  const allUntested = untested.length === checks.length;
  return (
    <section aria-label="Rules without a part or a test" className="statement-group">
      {unbound.length === 0 ? (
        <p>For every rule and decision the design names a part that is to carry it out.</p>
      ) : !hasDesign ? (
        <p>There is no design yet, so nothing carries out any rule or decision yet.</p>
      ) : (
        <Banner tone="danger">
          <p>What is written here and has no effect as the design stands:</p>
          <Gap rules={unbound} says={bindingWords} />
        </Banner>
      )}
      {untested.length === 0 ? (
        <p>Every rule and decision is linked to at least one test case.</p>
      ) : !hasPlan && allUntested ? (
        <Banner tone="warning">The test cases are written after approval, so no rule is checked by a test yet.</Banner>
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
