import { StatusChip, type Tone } from "../../components/StatusChip";
import { opportunityTexts } from "../../language/catalog/screens/opportunities";
import { useTexts } from "../../language/context";
import type { Entry } from "./useOpportunities";

const TONE: Record<Entry["state"], Tone> = { NEW: "info", ASSESSED: "warning", ACCEPTED: "ok", DECLINED: "neutral" };

export function StateChip({ entry }: { entry: Entry }) {
  const t = useTexts(opportunityTexts);
  return (
    <>
      <StatusChip tone={TONE[entry.state]} label={t.state[entry.state]} />
      {entry.changed_since_decision ? <StatusChip tone="warning" label={t.changed} /> : null}
    </>
  );
}

/** Amounts as recorded, one line per currency; nothing is converted or added. */
export function amountsText(amounts: Entry["amounts"], none: string): string {
  return amounts.length === 0 ? none : amounts.map((item) => `${item.amount} ${item.currency}`).join(", ");
}
