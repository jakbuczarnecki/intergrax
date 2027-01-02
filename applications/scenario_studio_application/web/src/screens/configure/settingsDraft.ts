import { type Carried, type Names } from "../shared/CarriedOver";
import type { IntegrationSetup } from "../shared/types";
import { configureScreenTexts } from "../../language/catalog/screens/configure";
import type { Language } from "../../language/language";
import { wordsIn } from "../shared/words";

export type Kind = IntegrationSetup["kind"];

/** What Studio offers; the service decides what the sandbox accepts. */
export const OFFERED: readonly Kind[] = ["FIXTURE_ADAPTER", "STUB_HTTP", "LOCAL_VECTOR_STORE"];

export interface Row {
  kind: Kind | "";
  adapter: string;
  secretName: string;
  secretRef: string;
  /**
   * What is stored with the adapter and not shown in the form, one `name: value` per line and without words of any
   * language. No input: only so that a change of it is noticed.
   */
  references: string;
  settings: string;
}

export interface Draft {
  /** The versions of the design and the settings the person started from. */
  base: { design: number; settings: number };
  /** The rows as they were then. */
  from: { input: { rows: Record<string, Row> }; names: Names };
  rows: Record<string, Row>;
  /** Set when the person took the input over to a newer version. */
  carried?: Carried[];
}

const EMPTY: Row = { kind: "", adapter: "", secretName: "", secretRef: "", references: "", settings: "" };

export function rowOf(setup: IntegrationSetup | undefined): Row {
  if (!setup) {
    return EMPTY;
  }
  const references = setup.secret_refs.map((binding) => `${binding.name}: ${binding.secret_ref}`).join("\n");
  const settings = Object.entries(setup.settings)
    .sort(([left], [right]) => (left < right ? -1 : 1))
    .map(([name, value]) => `${name}: ${value}`)
    .join("\n");
  return { ...EMPTY, kind: setup.kind, adapter: setup.adapter_ref, references, settings };
}

/** What is stored belongs to the adapter it was stored with; a typed reference replaces the stored ones. */
export function storedWith(own: Row, from: Row | undefined): Pick<Row, "references" | "settings"> {
  const same = from !== undefined && own.kind === from.kind && own.adapter.trim() === from.adapter.trim();
  const typed = own.secretName !== "" || own.secretRef !== "";
  return { references: same && !typed ? from.references : "", settings: same ? from.settings : "" };
}

export function storedText(row: Pick<Row, "references" | "settings">, language: Language): string {
  const t = configureScreenTexts[language];
  const lines = (stored: string) => stored.split("\n").filter(Boolean);
  return [...lines(row.references).map(t.storedReference), ...lines(row.settings).map(t.storedSetting)].join(", ");
}

export const isReference = (text: string) => text.startsWith("secretref:");

/** A row in words. A secret typed by mistake is never repeated, in neither of the two fields. */
export function told(row: Row, language: Language): string {
  const t = configureScreenTexts[language];
  const secret =
    row.secretName === "" && row.secretRef === ""
      ? ""
      : isReference(row.secretRef)
        ? t.toldSecret(row.secretRef)
        : t.toldInvalidSecret;
  const stored = storedText(row, language);
  return [
    row.kind ? wordsIn(language).INTEGRATION_KIND[row.kind] : t.toldNotConnected,
    row.adapter.trim() ? t.toldAdapter(row.adapter.trim()) : "",
    secret,
    stored ? t.toldStored(stored) : "",
  ]
    .filter(Boolean)
    .join("; ");
}
