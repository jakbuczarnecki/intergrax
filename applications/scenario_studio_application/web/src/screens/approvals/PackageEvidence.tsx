import { handlingWords } from "../shared/rules";
import { Origin, sourceOf } from "../shared/statements";
import { choiceWords } from "../shared/words";
import { type Reviewed } from "./reads";
import { FIELD_NAMES } from "./PackageIntent";

export function Tests({ reviewed }: { reviewed: Reviewed }) {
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

export function Connections({ reviewed }: { reviewed: Reviewed }) {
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

export function Changes({ reviewed }: { reviewed: Reviewed }) {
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
