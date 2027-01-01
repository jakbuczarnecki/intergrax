import { useState, type FormEvent } from "react";
import { Checkbox } from "../../components/Checkbox";
import { FileField } from "../../components/FileField";
import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { Button } from "../../components/Button";
import { StatusChip, type Tone } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { useDraft } from "../shared/drafts";
import { ActionFeedback } from "../shared/parts";
import { useAction } from "../shared/hooks";
import { useScenario } from "../shared/scenario";
import type { IntakeManifest } from "../shared/types";

const SCAN: Record<string, { tone: Tone; label: string }> = {
  PENDING: { tone: "info", label: "Scan pending" },
  SCAN_PASS: { tone: "ok", label: "Scan passed" },
  SCAN_FAIL: { tone: "danger", label: "Scan failed" },
  QUARANTINED: { tone: "warning", label: "Held in quarantine, not used" },
};

async function base64(file: File): Promise<string> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  for (const byte of bytes) {
    binary += String.fromCharCode(byte);
  }
  return btoa(binary);
}

const KINDS = ["TEXT", "PDF", "CSV", "JSON", "API_SAMPLE", "SYNTHETIC_FIXTURE", "OTHER"];

const USES = [
  ["DISCOVERY_ONLY", "Only to understand the problem"],
  ["FIXTURE_ONLY", "Only as test data"],
  ["READ_ONLY_SNAPSHOT", "As a read-only copy"],
] as const;

export function Uploads({ onStored }: { onStored: () => void }) {
  const { door, scenarioId } = useScenario();
  const [file, setFile] = useState<File>();
  const [batch, setBatch] = useDraft(`batch:${scenarioId}`, "", { unsaved: false });
  const [kind, setKind] = useState("TEXT");
  const [use, setUse] = useState<string>("DISCOVERY_ONLY");
  const [synthetic, setSynthetic] = useState(false);
  const [manifest, setManifest] = useDraft<IntakeManifest | null>(`manifest:${scenarioId}`, null, { unsaved: false });
  const action = useAction();
  const reason = !file
    ? "Choose a file."
    : !batch.trim()
      ? "Enter an upload batch ID."
      : synthetic
        ? undefined
        : "Confirm that the document is invented. Real documents are not accepted here.";

  function upload(event: FormEvent) {
    event.preventDefault();
    if (reason || !file) {
      return;
    }
    action.run(async () => {
      const { record } = await door.client.call(
        "intake_sources",
        {
          workspace_id: door.workspace,
          scenario_id: scenarioId,
          mission_id: batch.trim(),
          sources: [
            {
              source_id: file.name.replace(/[^A-Za-z0-9._-]/g, "-").replace(/^[^A-Za-z0-9]+/, "") || "document",
              source_kind: kind,
              origin: file.name,
              data_classification: "SYNTHETIC_LAB",
              allowed_use_scope: use,
              content_base64: await base64(file),
              retention_policy_ref: null,
            },
          ],
        },
        { workspace: door.workspace },
      );
      setManifest(record);
      setSynthetic(false);
      onStored();
      return "The document was received. Its state is in the table below.";
    });
  }

  return (
    <form onSubmit={upload} noValidate>
      <h2>Documents</h2>
      <p>
        Only synthetic (invented) documents. The service scans each upload; a document that has not passed the scan stays
        in quarantine, and Studio has no way around it.
      </p>
      <FileField label="Document file" onFile={setFile} />
      <TextField
        label="Upload batch ID"
        hint="Groups the documents sent together. Without spaces."
        type="text"
        value={batch}
        onChange={setBatch}
      />
      <SelectField
        label="Kind of document"
        value={kind}
        options={KINDS.map((item) => [item, item] as const)}
        onChange={setKind}
      />
      <SelectField label="Allowed use" value={use} options={USES} onChange={setUse} />
      <Checkbox className="check" checked={synthetic} onChange={setSynthetic}>
        This document is synthetic: it holds no real customer data.
      </Checkbox>
      <Button type="submit" disabledReason={reason}>
        Upload
      </Button>
      <ActionFeedback banner action={action} />
      {manifest ? (
        <Table
          caption="Last upload, as the service reported it"
          rows={manifest.sources}
          rowKey={(row) => row.source_id}
          emptyText="The batch has no document."
          columns={[
            { header: "Document", cell: (row) => row.origin },
            {
              header: "State",
              cell: (row) => <StatusChip {...(SCAN[row.validation_status] ?? { tone: "neutral", label: row.validation_status })} />,
            },
          ]}
        />
      ) : (
        <p className="muted">
          The service has no read operation for earlier uploads, so their scan state is not available here.
        </p>
      )}
    </form>
  );
}
