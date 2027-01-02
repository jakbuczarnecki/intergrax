// The package as recorded: its parts, the statements as written and what each one rests on.
import { Disclosure } from "../../components/Disclosure";
import { proposalTexts } from "../../language/catalog/screens/proposal";
import { useLanguage, useTexts } from "../../language/context";
import { formatMoment } from "../../language/format";
import { Tech } from "../shared/parts";
import type { Package } from "./useProposal";
import { ServiceSentence } from "../shared/ServiceSentence";

type Statement = Package["statements"][number];

/** The details whose value is a code of the service; every other value is shown as recorded. */
const CODED = ["standing", "confidence", "result", "solution_class", "verdict"];

export function Content({ item }: { item: Package }) {
  const t = useTexts(proposalTexts);
  const { language } = useLanguage();
  const environment = item.environment_class ? t.environments[item.environment_class] : t.notMeasured;

  return (
    <section aria-label={t.title}>
      <p>{t.version(item.version, formatMoment(language, item.created_at), item.created_by.principal_id)}</p>
      <p>
        {t.environment}: {environment}
      </p>
      <p>
        <strong>{t.commitment}</strong>
      </p>
      {item.parts.map((part) => (
        <section key={part.part} className="panel" aria-label={t.parts[part.part]}>
          <h2>{t.parts[part.part]}</h2>
          {part.present ? null : <p className="muted">{t.absent}</p>}
          <ul>
            {item.statements
              .filter((statement) => statement.part === part.part)
              .map((statement, index) => (
                <li key={index}>
                  <StatementView statement={statement} />
                </li>
              ))}
          </ul>
          {part.note ? (
            <Tech>
              <p>
                {t.serviceNote}:{" "}
                <span className="user-text">
                  <ServiceSentence message={part.note} source={part.note} />
                </span>
              </p>
            </Tech>
          ) : null}
        </section>
      ))}
    </section>
  );
}

function StatementView({ statement }: { statement: Statement }) {
  const t = useTexts(proposalTexts);
  const labels: Record<string, string | undefined> = t.details;
  const words: Record<string, string | undefined> = t.values;
  const { artifact_id, version } = statement.source_ref;
  const shown = (name: string, value: string) => (CODED.includes(name) ? (words[value] ?? value) : value);

  return (
    <>
      <p className="user-text">{statement.text}</p>
      {statement.proof_level ? <p>{t.proof}</p> : null}
      <ul>
        {statement.details.map((detail) => (
          <li key={detail.name}>
            {labels[detail.name] ?? detail.name}: {shown(detail.name, detail.value)}
          </li>
        ))}
      </ul>
      <Disclosure summary={t.evidence}>
        <p>{t.source(artifact_id, version, statement.source_member)}</p>
        {statement.evidence_refs.length ? (
          <ul>
            {statement.evidence_refs.map((reference) => (
              <li key={reference}>
                <code>{reference}</code>
              </li>
            ))}
          </ul>
        ) : (
          <p className="muted">{t.noEvidence}</p>
        )}
      </Disclosure>
    </>
  );
}
