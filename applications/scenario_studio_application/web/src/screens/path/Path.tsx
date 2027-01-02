// The path of one scenario from first contact to realized value: what is done, what waits for whom, what is next.
import { Link } from "react-router";
import { StatusChip, type Tone } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { pathTexts } from "../../language/catalog/screens/path";
import { shellTexts } from "../../language/catalog/shell";
import { useLanguage, useTexts } from "../../language/context";
import { formatMoment } from "../../language/format";
import { Load, NeedsWorkspace, ScreenFrame } from "../shared/parts";
import { useScenario } from "../shared/scenario";
import { ScreenIntro } from "../shared/ScreenIntro";
import { useStepSentence } from "../shared/stepSentences";
import type { ArtifactSummary, ScenarioSummary } from "../shared/types";
import { useWords } from "../shared/words";
import { durations, pathRows, type PathState } from "./rows";
import { usePath } from "./usePath";

const TONES: Record<PathState, Tone> = {
  done: "ok",
  waiting: "warning",
  refused: "danger",
  notReached: "neutral",
  unknown: "neutral",
};

export function Path({ scenarioId }: { scenarioId: string }) {
  const t = useTexts(pathTexts);
  const scenario = useScenario();
  return (
    <ScreenFrame title={t.title} scenarioId={scenarioId}>
      <ScreenIntro question={t.question} next={t.next} />
      {scenario.door.workspace ? (
        <Load state={scenario} label={t.theRecords}>
          {({ summary, artifacts }) =>
            summary ? <Steps summary={summary} artifacts={artifacts} /> : <p>{t.noScenario}</p>
          }
        </Load>
      ) : (
        <NeedsWorkspace />
      )}
    </ScreenFrame>
  );
}

function Steps({ summary, artifacts }: { summary: ScenarioSummary; artifacts: ArtifactSummary[] }) {
  const { door } = useScenario();
  const facts = usePath(door, summary, artifacts);
  const t = useTexts(pathTexts);
  const { step: steps } = useTexts(shellTexts);
  const { language } = useLanguage();
  const { who } = useWords();
  const sentence = useStepSentence();
  const moment = (timestamp: string) => formatMoment(language, timestamp);
  const lasted = (milliseconds: number) => {
    const minutes = Math.max(0, Math.floor(milliseconds / 60_000));
    return t.lasted(Math.floor(minutes / 1440), Math.floor(minutes / 60) % 24, minutes % 60);
  };

  return (
    <Load state={facts} label={t.theRecords}>
      {(found) => {
        const rows = pathRows(found, summary.scenario_id, { path: t, steps, sentence, who, moment });
        const took = durations(rows);
        return (
          <>
            <Table
              caption={t.caption}
              rows={rows}
              rowKey={(row) => row.id}
              emptyText={t.empty}
              columns={[
                { header: t.head.step, cell: (row) => row.name },
                { header: t.head.state, cell: (row) => <StatusChip tone={TONES[row.state]} label={t.state[row.state]} /> },
                { header: t.head.who, cell: (row) => row.who ?? "" },
                {
                  header: t.head.when,
                  cell: (row) => {
                    const duration = took.get(row.id);
                    if (!row.moment) {
                      return row.state === "waiting" ? t.noTime : "";
                    }
                    if (row.state === "waiting") {
                      return t.since(moment(row.moment), lasted(Date.now() - Date.parse(row.moment)));
                    }
                    if (row.state === "refused") {
                      return row.by ? t.refusedAt(moment(row.moment), who(row.by)) : moment(row.moment);
                    }
                    return (
                      <>
                        {row.by ? t.atBy(moment(row.moment), who(row.by)) : t.at(moment(row.moment))}
                        {duration === undefined ? null : <p className="muted">{t.took(lasted(duration))}</p>}
                      </>
                    );
                  },
                },
                { header: t.head.detail, cell: (row) => row.note },
                {
                  header: t.head.screen,
                  cell: (row) =>
                    row.to ? (
                      <Link to={row.to}>
                        {t.open} <span className="visually-hidden">{t.openStep(row.name)}</span>
                      </Link>
                    ) : row.id === "schedule" || row.id === "monitoring" ? (
                      t.noScreen
                    ) : (
                      ""
                    ),
                },
              ]}
            />
            <p className="muted">{t.counters}</p>
          </>
        );
      }}
    </Load>
  );
}
