import { useState, type FormEvent } from "react";
import { Checkbox } from "../../components/Checkbox";
import { FileField } from "../../components/FileField";
import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { Button } from "../../components/Button";
import { StatusChip } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { useDraft } from "../shared/drafts";
import { ActionFeedback } from "../shared/parts";
import { useAction } from "../shared/hooks";
import { useScenario } from "../shared/scenario";
import type { IntakeManifest } from "../shared/types";
import { useWords } from "../shared/words";
import { describeScreenTexts } from "../../language/catalog/screens/describe";
import { useTexts } from "../../language/context";

const SCAN_TONE = { PENDING: "info", SCAN_PASS: "ok", SCAN_FAIL: "danger", QUARANTINED: "warning" } as const;

async function base64(file: File): Promise<string> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  for (const byte of bytes) {
    binary += String.fromCharCode(byte);
  }
  return btoa(binary);
}

const USES = ["DISCOVERY_ONLY", "FIXTURE_ONLY", "READ_ONLY_SNAPSHOT"] as const;

export function Uploads({ onStored }: { onStored: () => void }) {
  const { door, scenarioId } = useScenario();
  const [file, setFile] = useState<File>();
  const [batch, setBatch] = useDraft(`batch:${scenarioId}`, "", { unsaved: false });
  const [kind, setKind] = useState("TEXT");
  const [use, setUse] = useState<string>("DISCOVERY_ONLY");
  const [synthetic, setSynthetic] = useState(false);
  const [manifest, setManifest] = useDraft<IntakeManifest | null>(`manifest:${scenarioId}`, null, { unsaved: false });
  const action = useAction();
  const t = useTexts(describeScreenTexts).uploads;
  const { SOURCE_KIND } = useWords();
  const scan: Record<string, string> = t.scan;
  const tones: Record<string, (typeof SCAN_TONE)[keyof typeof SCAN_TONE]> = SCAN_TONE;
  const reason = !file
    ? t.chooseFile
    : !batch.trim()
      ? t.enterBatch
      : synthetic
        ? undefined
        : t.confirmInvented;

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
      return t.received;
    });
  }

  return (
    <form onSubmit={upload} noValidate>
      <h2>{t.title}</h2>
      <p>
        {t.intro}
      </p>
      <FileField label={t.file} onFile={setFile} />
      <TextField
        label={t.batch}
        hint={t.batchHint}
        type="text"
        value={batch}
        onChange={setBatch}
      />
      <SelectField
        label={t.kind}
        value={kind}
        options={Object.entries(SOURCE_KIND)}
        onChange={setKind}
      />
      <SelectField label={t.use} value={use} options={USES.map((item) => [item, t.uses[item]] as const)} onChange={setUse} />
      <Checkbox className="check" checked={synthetic} onChange={setSynthetic}>
        {t.synthetic}
      </Checkbox>
      <Button type="submit" disabledReason={reason}>
        {t.upload}
      </Button>
      <ActionFeedback banner action={action} />
      {manifest ? (
        <Table
          caption={t.last}
          rows={manifest.sources}
          rowKey={(row) => row.source_id}
          emptyText={t.noDocument}
          columns={[
            { header: t.document, cell: (row) => row.origin },
            {
              header: t.state,
              cell: (row) => (
                <StatusChip
                  tone={tones[row.validation_status] ?? "neutral"}
                  label={scan[row.validation_status] ?? row.validation_status}
                />
              ),
            },
          ]}
        />
      ) : (
        <p className="muted">
          {t.noEarlier}
        </p>
      )}
    </form>
  );
}
