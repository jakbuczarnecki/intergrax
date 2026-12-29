// The server compares; this shows its findings. No score, order or ranking is computed here.
import { useState } from "react";
import { Banner } from "../../components/Banner";
import { Digest } from "../../components/Digest";
import { Field } from "../../components/Field";
import { StatusChip, type Tone } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import type { Scope } from "../shared/api";
import { NotAvailable, Tech } from "../shared/parts";
import { OpenRecord } from "../shared/record";
import { Confirmed } from "./Confirmed";
import { compare, type Comparison as Report, type MissionAddress } from "./requests";
import { say } from "./words";

const TONE: Record<Report["findings"][number]["status"], Tone> = {
  ELIGIBLE: "ok",
  DISQUALIFIED: "danger",
  INSUFFICIENT_EVIDENCE: "warning",
};

const newId = () => `comparison-${Date.now()}`;

export function ComparisonReport({ scenarioId, report }: { scenarioId: string; report: Report }) {
  return (
    <>
      <Banner tone="info">
        <p>
          <strong>{say(report.decision)}.</strong> Champion before: {report.champion_before ?? "none"}. Champion now:{" "}
          {report.champion_after ?? "none"}.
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
          { header: "Why", cell: (row) => row.reasons.map(say).join("; ") || "No reason against it" },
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
      <NotAvailable
        what="Pass rate, run time and cost side by side"
        why="The answer of the server holds findings, not the measured values."
      />
      <Tech>
        <p>
          Comparison <code>{report.comparison_id}</code> <Digest value={report.canonical_digest} />
        </p>
      </Tech>
    </>
  );
}

export function Comparison({
  scope,
  address,
  onChanged,
}: {
  scope: Scope;
  address: MissionAddress;
  onChanged: () => void;
}) {
  const [declaration, setDeclaration] = useState("");
  // Kept until an answer arrives: sending again after a lost answer repeats the same comparison.
  const [comparisonId, setComparisonId] = useState(newId);
  const [report, setReport] = useState<Report>();
  return (
    <>
      <NotAvailable
        what="Earlier comparisons"
        why="The API has no operation that reads a stored one; a comparison is shown only when it is made here."
      />
      <Confirmed
        name="Compare the evaluated candidates"
        does="The server checks every evaluated candidate against the measures declared before the first run and records the result. It may name a new champion."
        undo="No. The comparison stays recorded; a later one may name another champion."
        confirm="Yes, compare and record"
        disabledReason={declaration.trim() ? undefined : "Enter the digest of the declared measures first."}
        send={async () => {
          const answer = await compare(scope, address, comparisonId, declaration.trim());
          setReport(answer);
          setComparisonId(newId());
          onChanged();
          return `The server answered: ${say(answer.decision)}.`;
        }}
      >
        <Field
          label="Digest of the declared measures"
          hint="The person who declared the measures received it. The API cannot look it up."
        >
          {(input) => (
            <input {...input} type="text" value={declaration} onChange={(event) => setDeclaration(event.target.value)} />
          )}
        </Field>
      </Confirmed>
      {report ? <ComparisonReport scenarioId={scope.scenarioId} report={report} /> : null}
    </>
  );
}
