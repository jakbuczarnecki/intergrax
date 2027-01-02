// The measures of a mission: what is declared, and the form that declares them once. No value is preset or suggested.
import { TextField } from "../../components/TextField";
import { Button } from "../../components/Button";
import { Digest } from "../../components/Digest";
import { Table } from "../../components/Table";
import { useWords } from "../shared/words";
import { useTexts } from "../../language/context";
import { comparisonTexts } from "../../language/catalog/screens/comparison";
import type { Scope } from "../shared/api";
import { useDraft, useDraftStored } from "../shared/drafts";
import type { Loaded } from "../shared/hooks";
import { Load } from "../shared/parts";
import { Choice } from "../shared/runIds";
import { Confirmed } from "./Confirmed";
import { declareMetrics, type Declaration, type MetricRule, type MissionAddress } from "./requests";

function Rules({ rules, caption }: { rules: readonly MetricRule[]; caption: string }) {
  const t = useTexts(comparisonTexts);
  return (
    <Table
      caption={caption}
      columns={[
        { header: t.priority, cell: (row) => rules.indexOf(row) + 1 },
        { header: t.measure, cell: (row) => t.metric[row.metric] },
        { header: t.directionLabel, cell: (row) => t.direction[row.direction] },
        { header: t.threshold, cell: (row) => row.threshold },
      ]}
      rows={[...rules]}
      rowKey={(row) => row.metric}
      emptyText={t.noMeasureAdded}
    />
  );
}

/** The whole number the text states, or `null`. */
function threshold(text: string): number | null {
  const value = /^\d+$/.test(text) ? Number(text) : Number.NaN;
  return Number.isSafeInteger(value) ? value : null;
}

interface Draft {
  rules: MetricRule[];
  metric: string;
  direction: string;
  text: string;
}

const EMPTY: Draft = { rules: [], metric: "", direction: "", text: "" };

function Form({ scope, address, onChanged }: { scope: Scope; address: MissionAddress; onChanged: () => void }) {
  const key = `measures ${address.missionId}`;
  const t = useTexts(comparisonTexts);
  const [draft, setDraft, clear] = useDraft<Draft>(key, EMPTY);
  const stored = useDraftStored<Draft>(key);
  const { rules, metric, direction, text } = draft;
  const value = threshold(text.trim());
  const open = Object.entries(t.metric).filter(([key]) => !rules.some((rule) => rule.metric === key));
  return (
    <Confirmed
      name={t.declareName}
      does={t.declareDoes}
      undo={t.declareUndo}
      confirm={t.declareConfirm}
      disabledReason={rules.length > 0 ? undefined : t.addFirst}
      send={async () => {
        await declareMetrics(scope, address, rules);
        stored(draft);
        onChanged();
        return t.declared;
      }}
    >
      <Choice label={t.measure} value={metric} options={open} onChange={(next) => setDraft({ ...draft, metric: next })} />
      <Choice label={t.directionLabel} value={direction} options={Object.entries(t.direction)} onChange={(next) => setDraft({ ...draft, direction: next })} />
      <TextField
        label={t.threshold}
        hint={t.thresholdHint}
        type="text"
        inputMode="numeric"
        value={text}
        onChange={(next) => setDraft({ ...draft, text: next })}
      />
      <Button
        disabledReason={metric && direction && value !== null ? undefined : t.chooseAll}
        onClick={() =>
          setDraft({
            ...EMPTY,
            rules: [
              ...rules,
              {
                metric: metric as MetricRule["metric"],
                direction: direction as MetricRule["direction"],
                threshold: value as number,
              },
            ],
          })
        }
      >
        {t.add}
      </Button>
      <Rules rules={rules} caption={t.toDeclare} />
      {rules.length > 0 ? <Button onClick={clear}>{t.startOver}</Button> : null}
    </Confirmed>
  );
}

export function Declarations({
  scope,
  address,
  declarations,
  onChanged,
}: {
  scope: Scope;
  address: MissionAddress;
  declarations: Loaded<Declaration[]>;
  onChanged: () => void;
}) {
  const t = useTexts(comparisonTexts);
  const { when, who } = useWords();
  return (
    <>
      <Load state={declarations} label={t.theMeasures}>
        {(found) => (
          <>
            {found.map((item) => (
              <div key={item.declaration_digest}>
                <Rules rules={item.rules} caption={t.declaredCaption} />
                <p>
                  {t.declaredLine(when(item.declared_at), who(item.declared_by))} <Digest value={item.declaration_digest} />
                </p>
                {item.confirmed ? null : (
                  <p>{t.notConfirmed}</p>
                )}
              </div>
            ))}
            {found.length === 0 ? <p>{t.noDeclared}</p> : null}
          </>
        )}
      </Load>
      {declarations.data && !declarations.data.some((item) => item.confirmed) ? (
        <Form scope={scope} address={address} onChanged={onChanged} />
      ) : null}
    </>
  );
}
