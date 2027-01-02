import { DescriptionList, Term } from "../../components/DescriptionList";
import { useRuleWords } from "../shared/rules";
import { Origin, sourceOf } from "../shared/statements";
import { ChangedPart, Side } from "../shared/changes";
import { useWords } from "../shared/words";
import { type Reviewed } from "./reads";
import { approvalPackageTexts } from "../../language/catalog/screens/approvalPackage";
import { useTexts } from "../../language/context";

export function Tests({ reviewed }: { reviewed: Reviewed }) {
  const { pack, specification } = reviewed;
  const t = useTexts(approvalPackageTexts);
  const { words } = useWords();
  const { handlingWords } = useRuleWords();
  const plan = pack.test_plan;
  const covered = new Set(plan?.test_cases.flatMap((item) => item.acceptance_criterion_ids));
  const uncovered = specification.acceptance_criteria.filter((item) => !covered.has(item.criterion_id));
  const verdict = pack.last_verdict;
  const failed = verdict?.criteria.filter((item) => item.result !== "PASS") ?? [];
  const statement = (id: string) =>
    specification.acceptance_criteria.find((item) => item.criterion_id === id)?.statement ?? id;
  return (
    <section aria-label={t.testsHeading} className="statement-group">
      <h2>{t.testsHeading}</h2>
      {plan === null ? (
        <p>{t.noPlan}</p>
      ) : (
        <>
          <h3>{t.planned(plan.test_cases.length)}</h3>
          <ul>
            {plan.test_cases.map((item) => (
              <li key={item.test_id} className="user-text">
                {t.testCase(
                  words(item.kind),
                  item.description,
                  item.expected_outcome,
                  handlingWords(item.expected_handling),
                )}
              </li>
            ))}
          </ul>
          <h3>{t.uncoveredHeading}</h3>
          {uncovered.length === 0 ? (
            <p>{t.allCovered}</p>
          ) : (
            <ul>
              {uncovered.map((item) => (
                <li key={item.criterion_id} className="user-text">
                  {t.noCase(item.statement)}
                </li>
              ))}
            </ul>
          )}
        </>
      )}
      <h3>{t.lastResult}</h3>
      {verdict === null ? (
        <p>{t.noResult}</p>
      ) : (
        <>
          <p>
            {t.run} <code>{verdict.run_id}</code>: {words(verdict.overall)}
          </p>
          {failed.length === 0 ? (
            <p>{t.noneFailed}</p>
          ) : (
            <ul>
              {failed.map((item) => (
                <li key={item.criterion_id} className="user-text">
                  {words(item.result)}: {statement(item.criterion_id)}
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
  const t = useTexts(approvalPackageTexts);
  const { choiceWords, words } = useWords();
  return (
    <section aria-label={t.connections} className="statement-group">
      <h2>{t.connections}</h2>
      {required.length === 0 ? (
        <p>{t.noConnection}</p>
      ) : (
        <ul>
          {required.map((item) => (
            <li key={item.integration_id}>
              <span className="user-text">{item.purpose}</span>
              {t.theScenario(choiceWords(item.direction))}{" "}
              <Origin
                statement={sourceOf(reviewed.sources, "integrations_required", item.integration_id)}
                discovery={reviewed.sources.discovery}
              />
            </li>
          ))}
        </ul>
      )}
      {plan === null ? (
        <p>{t.noConnectionSettings}</p>
      ) : (
        <ul>
          {plan.integrations.map((item) => (
            <li key={item.integration_id}>
              {item.adapter_ref} ({words(item.kind)}). {t.network}{" "}
              {item.network_egress.mode === "DENY_ALL" ? t.noAccess : item.network_egress.allowlist.join(", ")}.{" "}
              {t.secrets}{" "}
              {item.secret_refs.map((secret) => `${secret.name}: ${secret.secret_ref}`).join(", ") || t.none}.{" "}
              {t.settingsLabel}{" "}
              <span className="user-text">
                {Object.entries(item.settings)
                  .map(([name, value]) => `${name}: ${value}`)
                  .join(", ") || t.none}
              </span>
              .
              {item.prod_q_required ? t.needsQualification : ""}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

export function Changes({ reviewed }: { reviewed: Reviewed }) {
  const { pack, diff } = reviewed;
  const t = useTexts(approvalPackageTexts);
  const { words } = useWords();
  return (
    <section aria-label={t.changes} className="statement-group">
      <h2>{t.changes}</h2>
      {!pack.previous_approved_ref || !diff ? (
        <p>{t.noEarlier}</p>
      ) : diff.changes.length === 0 ? (
        <p>{t.noChange(pack.previous_approved_ref.version)}</p>
      ) : (
        <>
          <p>{t.comparedWith(pack.previous_approved_ref.version)}</p>
          <ul>
            {diff.changes.map((change) => (
              <li key={`${change.section} ${change.key}`} className="user-text">
                <p>
                  {words(change.change)}: <ChangedPart change={change} />
                </p>
                <DescriptionList>
                  <Term name={t.before}>
                    <Side text={change.before} name={change.key} />
                  </Term>
                  <Term name={t.after}>
                    <Side text={change.after} name={change.key} />
                  </Term>
                </DescriptionList>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}
