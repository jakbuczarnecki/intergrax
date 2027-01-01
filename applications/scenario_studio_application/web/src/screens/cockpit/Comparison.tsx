// The server compares; this shows its findings and measured values. No score, order or ranking is computed here.
import { useState, Fragment } from "react";
import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Digest } from "../../components/Digest";
import { StatusChip, type Tone } from "../../components/StatusChip";
import { RuledOut } from "./RuledOut";
import { Table } from "../../components/Table";
import { when, who } from "../shared/words";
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
import { say } from "./words";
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
  return (
    <>
      <Banner tone="info">
        <p>
          <strong>{say(report.decision)}.</strong> Champion before: {report.champion_before ?? "none"}. Champion now:{" "}
          {report.champion_after ?? "none"}. {ruledOut ? <RuledOut /> : null}
        </p>
      </Banner>
      <Table
        caption="Findings for each candidate, in the order of the server; the order is not a ranking"
        columns={[
          { header: "Candidate", cell: (row) => <code>{row.candidate_id}</code> },
          {
            header: "Finding",
            cell: (row) => <StatusChip tone={TONE[row.status] ?? "neutral"} label={say(row.status)} />,
          },
          { header: "Why", cell: (row) =>
              row.reasons.length === 0
                ? "No reason against it"
                : row.reasons.map((reason, index) => (
                    <Fragment key={reason}>
                      {index > 0 ? "; " : null}
                      <ServerCode value={reason} />
                    </Fragment>
                  )),
          },
          {
            header: "Evidence",
            cell: (row) => (
              <>
                {row.evaluation_report_ref ? (
                  <OpenRecord
                    scenarioId={scenarioId}
                    target={row.evaluation_report_ref}
                    name={`Business evaluation of ${row.candidate_id}`}
                  />
                ) : (
                  "Business evaluation: not recorded"
                )}{" "}
                {row.safety_report_ref ? (
                  <OpenRecord
                    scenarioId={scenarioId}
                    target={row.safety_report_ref}
                    name={`Safety report of ${row.candidate_id}`}
                  />
                ) : (
                  "Safety report: not recorded"
                )}
              </>
            ),
          },
        ]}
        rows={report.findings}
        rowKey={(row) => row.candidate_id}
        emptyText="The server returned no finding."
      />
      <p>Not compared, because no business result is recorded: {report.not_evaluated.join(", ") || "none"}.</p>
      <Tech>
        <p>
          Comparison <code>{report.comparison_id}</code> <Digest value={report.canonical_digest} />
        </p>
      </Tech>
    </>
  );
}

type Measured = StoredComparison["comparison"]["candidates"][number];

const measure = (value: number | null | undefined, text: (value: number) => string) =>
  value === null || value === undefined ? "Not recorded" : text(value);

function MeasuredValues({ candidates }: { candidates: Measured[] }) {
  return (
    <Table
      caption="Measured values of the compared candidates"
      columns={[
        { header: "Candidate", cell: (row) => <code>{row.candidate_id}</code> },
        {
          header: "Acceptance pass rate",
          cell: (row) => measure(row.business_metrics.acceptance_pass_rate_bp, (value) => `${value / 100} %`),
        },
        { header: "Run time", cell: (row) => measure(row.business_metrics.runtime_ms_p50, (value) => `${value} ms`) },
        {
          header: "Total cost, smallest unit",
          cell: (row) => measure(row.business_metrics.cost_total_minor, String),
        },
      ]}
      rows={candidates}
      rowKey={(row) => row.candidate_id}
      emptyText="No candidate was compared."
    />
  );
}

function Opened({ scope, missionId, comparisonId }: { scope: Scope; missionId: string; comparisonId: string }) {
  const state = useLoad(`${scope.workspace} ${scope.scenarioId} ${missionId} ${comparisonId}`, () =>
    readComparison(scope, missionId, comparisonId),
  );
  return (
    <Load state={state} label="the comparison">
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
        name="Compare the evaluated candidates"
        does="The server checks every evaluated candidate against the measures declared before the first run and records the result. It may name a new champion."
        undo="No. The comparison stays recorded; a later one may name another champion."
        confirm="Yes, compare and record"
        disabledReason={
          declaration
            ? undefined
            : declared === undefined
              ? "The declared measures are not read yet."
              : "Choose the declared measures first."
        }
        send={async () => {
          const id = sent?.declaration === declaration ? sent.id : freshId;
          setSent({ id, declaration });
          const answer = await compare(scope, address, id, declaration);
          setOpened(answer.comparison_id);
          forgetSent();
          setFreshId(newId());
          onChanged();
          return `The server answered: ${say(answer.decision)}.`;
        }}
      >
        <Choice
          label="Declared measures to compare on"
          value={declaration}
          options={usable.map((item) => [
            item.declaration_digest,
            `Declared ${when(item.declared_at)} by ${who(item.declared_by)}`,
          ])}
          onChange={setChosen}
        />
      </Confirmed>
      <Load state={earlier} label="the earlier comparisons">
        {(found) => (
          <Table
            caption="Recorded comparisons of this mission, newest first"
            columns={[
              { header: "Made", cell: (row) => `${when(row.compared_at)} by ${who(row.compared_by)}` },
              { header: "Outcome", cell: (row) => say(row.decision) },
              {
                header: "Champion after",
                cell: (row) => (
                  <>
                    {row.champion_after ?? "none"}{" "}
                    {row === found[0] && ruledOut !== null && row.champion_after === ruledOut ? <RuledOut /> : null}
                  </>
                ),
              },
              {
                header: "Values",
                cell: (row) => (
                  <Button onClick={() => setOpened(row.comparison_id)}>
                    Show <span className="visually-hidden">{`the comparison of ${when(row.compared_at)}`}</span>
                  </Button>
                ),
              },
            ]}
            rows={found}
            rowKey={(row) => row.comparison_id}
            emptyText="No comparison is recorded for this mission yet."
          />
        )}
      </Load>
      {opened ? <Opened key={opened} scope={scope} missionId={address.missionId} comparisonId={opened} /> : null}
    </>
  );
}
