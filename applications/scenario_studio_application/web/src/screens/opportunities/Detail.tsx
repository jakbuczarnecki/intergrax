// One opportunity: where the loss was found, its history, the decision and the scenarios that answer it.
import { Link } from "react-router";
import { Banner } from "../../components/Banner";
import { opportunityTexts } from "../../language/catalog/screens/opportunities";
import { useLanguage, useTexts } from "../../language/context";
import { formatMoment } from "../../language/format";
import { OpenScenarioForm } from "../shared/OpenScenarioForm";
import { Decide } from "./Decide";
import { amountsText, StateChip } from "./parts";
import type { Entry, Opportunities } from "./useOpportunities";

export function Detail({ entry, model }: { entry: Entry; model: Opportunities }) {
  const t = useTexts(opportunityTexts);
  const { language } = useLanguage();
  const options = entry.assessments.reduce((count, item) => count + item.option_ids.length, 0);
  const open = entry.state === "NEW" || entry.state === "ASSESSED" || entry.changed_since_decision;

  return (
    <section className="panel" aria-label={t.detail(entry.opportunity_id)}>
      <h2>{t.detail(entry.opportunity_id)}</h2>
      <p>
        <StateChip entry={entry} /> <strong>{amountsText(entry.amounts, t.noAmount)}</strong>
      </p>
      <p>{t.seen(formatMoment(language, entry.first_seen), formatMoment(language, entry.last_seen))}</p>
      <p>{entry.assessments.length === 0 ? t.notAssessed : t.assessed(options)}</p>
      <h3>{t.findings}</h3>
      <ul>
        {entry.findings.map((item) => (
          <li key={`${item.run_id}/${item.finding_id}/${item.line_id}`}>
            {t.finding(item.scenario_id, item.run_id, item.finding_id)}
          </li>
        ))}
      </ul>
      <h3>{t.history}</h3>
      <ul>
        {entry.history.map((event) => (
          <li key={`${event.at}/${event.kind}`}>
            {formatMoment(language, event.at)}: {t.event[event.kind]}
            {event.choice ? `, ${t.state[event.choice]}` : ""}
            {event.by ? `, ${t.by(event.by.principal_id)}` : ""}
            {event.amounts.length ? ` (${amountsText(event.amounts, t.noAmount)})` : ""}
          </li>
        ))}
      </ul>
      {open ? <Decide entry={entry} model={model} /> : <Banner tone="info">{t.decide.decided}</Banner>}
      <h3>{t.scenario.title}</h3>
      {entry.answered_by?.length ? (
        <ul>
          {entry.answered_by.map((item) => (
            <li key={item.scenario_id}>
              <Link to={`/scenarios/${encodeURIComponent(item.scenario_id)}`}>{t.scenario.link(item.scenario_id)}</Link>
            </li>
          ))}
        </ul>
      ) : (
        <p className="muted">{t.scenario.none}</p>
      )}
      {entry.state === "ACCEPTED" ? (
        <OpenScenarioForm
          opportunityId={entry.opportunity_id}
          open={(order, opened) => model.open(order, t.scenario.done, opened)}
        />
      ) : (
        <p className="muted">{t.scenario.waiting}</p>
      )}
    </section>
  );
}
