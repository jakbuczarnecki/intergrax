import { useDraft } from "../shared/drafts";
import type { Truth } from "./CaseFields";

/** The cases this browser holds after they were sent, for the second request and for the evaluation. */
export const useStatedCases = (scenarioId: string) =>
  useDraft<Truth | null>(`acceptance cases ${scenarioId}`, null, { unsaved: false });

/** A file made in the browser; nothing is requested. */
export function saveCases(scenarioId: string, truth: Truth) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(truth, null, 2)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `${scenarioId}-acceptance-cases.json`;
  link.click();
  URL.revokeObjectURL(url);
}
