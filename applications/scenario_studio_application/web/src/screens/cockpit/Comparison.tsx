// The server compares; this shows its findings and measured values. No score, order or ranking is computed here.
import { useState, Fragment } from "react";
import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Digest } from "../../components/Digest";
import { StatusChip, type Tone } from "../../components/StatusChip";
import { RuledOut } from "./RuledOut";
import { Table } from "../../components/Table";
import { useWords } from "../shared/words";
import { useTexts } from "../../language/context";
import { comparisonTexts } from "../../language/catalog/screens/comparison";
import type { Scope } from "../shared/api";
import { useDraft } from "../shared/drafts";
import { useLoad } from "../shared/hooks";
import { Load, Tech } from "../shared/parts";
import { OpenRecord } from "../shared/record";
import { Choice } from "../shared/runIds";
import { Confirmed } from "./Confirmed";
import { Declarations } from "./Declarations";
import {
  compare,
  listComparisons,
  listDeclarations,
  readComparison,
  type Comparison as Report,
  type MissionAddress,
  type StoredComparison,
} from "./requests";
import { useMissionWords } from "./words";
import { ServerCode } from "../shared/ServerCode";

const TONE: Record<Report["findings"][number]["status"], Tone> = {
  ELIGIBLE: "ok",
  DISQUALIFIED: "danger",
  INSUFFICIENT_EVIDENCE: "warning",
};

const newId = () => `comparison-${Date.now()}`;

export function ComparisonReport({ scenarioId, report }: { scenarioId: string; report: Report }) {
  const ruledOut = report.findings.some(
    (item) => item.candidate_id === report.champion_after && item.status === "DISQUALIFIED",
  );
  const t = useTexts(comparisonTexts);
  const { say } = useMissionWords();
  return (
    <>
      <Banner tone="info">
        <p>
          <strong>{say(report.decision)}.</strong>{" "}
          {t.champions(report.champion_before ?? t.noChampion, report.champion_after ?? t.noChampion)}{" "}
          {ruledOut ? <RuledOut /> : null}
        </p>
      </Banner>
      <Table
        caption={t.findingsCaption}
        columns={[
          { header: t.candidate, cell: (row) => <code>{row.candidate_id}</code> },
          {
            header: t.finding,
            cell: (row) => <StatusChip tone={TONE[row.status] ?? "neutral"} label={say(row.status)} />,
          },
          { header: t.why, cell: (row) =>
              row.reasons.length === 0
                ? t.noReasonAgainst
                : row.reasons.map((reason, index) => (
                    <Fragment key={reason}>
                      {index > 0 ? "; " : null}
                      <ServerCode value={reason} />
                    </Fragment>
                  )),
          },
          {
            header: t.evidence,
            cell: (row) => (
              <>
                {row.evaluation_report_ref ? (
                  <OpenRecord
                    scenarioId={scenarioId}
                    target={row.evaluation_report_ref}
                    name={t.evaluationOf(row.candidate_id)}
                  />
                ) : (
                  t.noEvaluation
                )}{" "}
                {row.safety_report_ref ? (
                  <OpenRecord
                    scenarioId={scenarioId}
                    target={row.safety_report_ref}
                    name={t.safetyOf(row.candidate_id)}
                  />
                ) : (
                  t.noSafety
                )}
              </>
            ),
          },
        ]}
        rows={report.findings}
        rowKey={(row) => row.candidate_id}
        emptyText={t.noFinding}
      />
      <p>{t.notCompared(report.not_evaluated.join(", ") || t.noChampion)}</p>
      <Tech>
        <p>
          {t.techComparison} <code>{report.comparison_id}</code> <Digest value={report.canonical_digest} />
        </p>
      </Tech>
    </>
  );
}

type Measured = StoredComparison["comparison"]["candidates"][number];

function MeasuredValues({ candidates }: { candidates: Measured[] }) {
  const t = useTexts(comparisonTexts);
  const measure = (value: number | null | undefined, text: (value: number) => string) =>
    value === null || value === undefined ? t.notRecorded : text(value);
  return (
    <Table
      caption={t.valuesCaption}
      columns={[
        { header: t.candidate, cell: (row) => <code>{row.candidate_id}</code> },
        {
          header: t.passRate,
          cell: (row) => measure(row.business_metrics.acceptance_pass_rate_bp, (value) => t.percent(value / 100)),
        },
        { header: t.runTime, cell: (row) => measure(row.business_metrics.runtime_ms_p50, (value) => `${value} ms`) },
        {
          header: t.totalCost,
          cell: (row) => measure(row.business_metrics.cost_total_minor, String),
        },
      ]}
      rows={candidates}
      rowKey={(row) => row.candidate_id}
      emptyText={t.nothingCompared}
    />
  );
}

function Opened({ scope, missionId, comparisonId }: { scope: Scope; missionId: string; comparisonId: string }) {
  const state = useLoad(`${scope.workspace} ${scope.scenarioId} ${missionId} ${comparisonId}`, () =>
    readComparison(scope, missionId, comparisonId),
  );
  const t = useTexts(comparisonTexts);
  return (
    <Load state={state} label={t.theComparison}>
      {(found) => (
        <>
          <ComparisonReport scenarioId={scope.scenarioId} report={found.report} />
          <MeasuredValues candidates={found.comparison.candidates} />
        </>
      )}
    </Load>
  );
}

export function Comparison({
  scope,
  address,
  readKey,
  turn,
  ruledOut,
  onChanged,
}: {
  scope: Scope;
  address: MissionAddress;
  readKey: string;
  /** Changes after an action on this mission, so its records are read again. */
  turn: number;
  /** The champion, when the newest comparison ruled it out. */
  ruledOut: string | null;
  onChanged: () => void;
}) {
  const [chosen, setChosen] = useState("");
  const t = useTexts(comparisonTexts);
  const { when, who } = useWords();
  const { say } = useMissionWords();
  // Kept until an answer arrives, also across screens: sending again repeats the same comparison.
  const [sent, setSent, forgetSent] = useDraft<{ id: string; declaration: string } | null>(
    `comparison ${scope.scenarioId} ${address.missionId}`,
    null,
    { unsaved: false },
  );
  const [freshId, setFreshId] = useState(newId);
  const [opened, setOpened] = useState("");
  const declarations = useLoad(readKey, () => listDeclarations(scope, address.missionId), turn);
  const earlier = useLoad(readKey, () => listComparisons(scope, address.missionId), turn);
  const declared = declarations.data ?? declarations.kept;
  const usable = declared?.filter((item) => item.confirmed) ?? [];
  const declaration =
    chosen || sent?.declaration || (usable.length === 1 ? (usable[0]?.declaration_digest ?? "") : "");
  return (
    <>
      <Declarations scope={scope} address={address} declarations={declarations} onChanged={onChanged} />
      <Confirmed
        name={t.compareName}
        does={t.compareDoes}
        undo={t.compareUndo}
        confirm={t.compareConfirm}
        disabledReason={
          declaration
            ? undefined
            : declared === undefined
              ? t.notReadYet
              : t.chooseMeasures
        }
        send={async () => {
          const id = sent?.declaration === declaration ? sent.id : freshId;
          setSent({ id, declaration });
          const answer = await compare(scope, address, id, declaration);
          setOpened(answer.comparison_id);
          forgetSent();
          setFreshId(newId());
          onChanged();
          return t.answered(say(answer.decision));
        }}
      >
        <Choice
          label={t.measuresChoice}
          value={declaration}
          options={usable.map((item) => [
            item.declaration_digest,
            t.declaredOption(when(item.declared_at), who(item.declared_by)),
          ])}
          onChange={setChosen}
        />
      </Confirmed>
      <Load state={earlier} label={t.earlier}>
        {(found) => (
          <Table
            caption={t.earlierCaption}
            columns={[
              { header: t.made, cell: (row) => t.by(when(row.compared_at), who(row.compared_by)) },
              { header: t.outcome, cell: (row) => say(row.decision) },
              {
                header: t.championAfter,
                cell: (row) => (
                  <>
                    {row.champion_after ?? t.noChampion}{" "}
                    {row === found[0] && ruledOut !== null && row.champion_after === ruledOut ? <RuledOut /> : null}
                  </>
                ),
              },
              {
                header: t.values,
                cell: (row) => (
                  <Button onClick={() => setOpened(row.comparison_id)}>
                    {t.show} <span className="visually-hidden">{t.comparisonOf(when(row.compared_at))}</span>
                  </Button>
                ),
              },
            ]}
            rows={found}
            rowKey={(row) => row.comparison_id}
            emptyText={t.noComparison}
          />
        )}
      </Load>
      {opened ? <Opened key={opened} scope={scope} missionId={address.missionId} comparisonId={opened} /> : null}
    </>
  );
}
