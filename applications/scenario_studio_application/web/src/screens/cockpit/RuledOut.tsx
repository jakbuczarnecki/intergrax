import { StatusChip } from "../../components/StatusChip";
import { useTexts } from "../../language/context";
import { cockpitScreenTexts } from "../../language/catalog/screens/cockpit";

/** The champion whose results a later run or comparison no longer supports. */
export function RuledOut() {
  const t = useTexts(cockpitScreenTexts);
  return <StatusChip tone="danger" label={t.championRuledOut} />;
}
