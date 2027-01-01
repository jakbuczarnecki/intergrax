import { type Carried, type Names } from "../shared/CarriedOver";
import type { IntegrationSetup } from "../shared/types";

export type Kind = IntegrationSetup["kind"];

export const KINDS: Record<Kind, string> = {
  FIXTURE_ADAPTER: "Test fixture: invented data, not a real system",
  STUB_HTTP: "Test stub: answers like a system, is not one",
  LOCAL_VECTOR_STORE: "Local search store inside the sandbox",
  VENDOR_SANDBOX: "A vendor's test system, not the real one",
  LIVE_VENDOR: "A real system",
};

/** What Studio offers; the service decides what the sandbox accepts. */
export const OFFERED: readonly Kind[] = ["FIXTURE_ADAPTER", "STUB_HTTP", "LOCAL_VECTOR_STORE"];

export interface Row {
  kind: Kind | "";
  adapter: string;
  secretName: string;
  secretRef: string;
  /** What is stored with the adapter and not shown in the form. No input: only so that a change of it is noticed. */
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
  const references = setup.secret_refs.map((binding) => `secret reference ${binding.name}: ${binding.secret_ref}`).join(", ");
  const settings = Object.entries(setup.settings)
    .sort(([left], [right]) => (left < right ? -1 : 1))
    .map(([name, value]) => `setting ${name}: ${value}`)
    .join(", ");
  return { ...EMPTY, kind: setup.kind, adapter: setup.adapter_ref, references, settings };
}

/** What is stored belongs to the adapter it was stored with; a typed reference replaces the stored ones. */
export function storedWith(own: Row, from: Row | undefined): Pick<Row, "references" | "settings"> {
  const same = from !== undefined && own.kind === from.kind && own.adapter.trim() === from.adapter.trim();
  const typed = own.secretName !== "" || own.secretRef !== "";
  return { references: same && !typed ? from.references : "", settings: same ? from.settings : "" };
}

export const storedText = (row: Pick<Row, "references" | "settings">) => [row.references, row.settings].filter(Boolean).join(", ");

export const isReference = (text: string) => text.startsWith("secretref:");

/** A row in words. A secret typed by mistake is never repeated, in neither of the two fields. */
export function told(row: Row): string {
  const secret =
    row.secretName === "" && row.secretRef === ""
      ? ""
      : isReference(row.secretRef)
        ? `a secret reference ${row.secretRef}`
        : "a secret field without a valid reference";
  return [
    row.kind ? KINDS[row.kind] : "not connected",
    row.adapter.trim() ? `adapter ${row.adapter.trim()}` : "",
    secret,
    storedText(row) ? `stored with it: ${storedText(row)}` : "",
  ]
    .filter(Boolean)
    .join("; ");
}
