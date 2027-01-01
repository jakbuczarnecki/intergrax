import { useState } from "react";
import { Checkbox } from "../../components/Checkbox";
import { TextArea } from "../../components/TextArea";
import { Button } from "../../components/Button";
import { Dialog } from "../../components/Dialog";
import { latestOfKind, listArtifacts, type Scope } from "../shared/api";
import { useAction } from "../shared/hooks";
import { ActionFeedback, Tech } from "../shared/parts";
import { versionRef } from "../shared/authoring";
import { type Admission } from "./records";

export function Export({ scope, dossier }: { scope: Scope; dossier: Admission }) {
  const [asking, setAsking] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  const [reason, setReason] = useState("");
  const [exported, setExported] = useState<string>();
  const action = useAction();

  function approveAndExport() {
    setAsking(false);
    action.run(async () => {
      const artifacts = await listArtifacts(scope);
      const [current] = await latestOfKind<Admission>(scope, artifacts, "admission-dossier");
      if (current?.canonical_digest !== dossier.canonical_digest) {
        return {
          blocked: `Not approved: the current dossier is not the version you reviewed (version ${dossier.version}). Reload the page and review it again.`,
        };
      }
      const options = { workspace: scope.workspace };
      const ref = versionRef(dossier);
      const { record: approval } = await scope.client.call(
        "approve_dossier_export",
        {
          workspace_id: scope.workspace,
          scenario_id: scope.scenarioId,
          dossier_ref: ref,
          reviewed_digest: dossier.canonical_digest,
          reason: reason.trim(),
          decision_proposal: null,
        },
        options,
      );
      const request = {
        schema_version: "sfx.dossier_export_request.v1" as const,
        workspace_id: scope.workspace,
        scenario_id: scope.scenarioId,
        dossier_ref: ref,
        approval,
      };
      const answer = await scope.client.call("dossier_export", request, options);
      setExported("canonical_json" in answer ? String(answer.canonical_json) : undefined);
      return `Dossier version ${dossier.version} approved for export and exported.`;
    });
  }

  return (
    <div>
      <Button
        authority="L2"
        onClick={() => {
          setConfirmed(false);
          setAsking(true);
        }}
      >
        Approve and export
      </Button>
      <p className="muted">Records your approval of exactly this version. The server refuses the person who asked for it.</p>
      <Dialog open={asking} title="Approve the export of this dossier" onClose={() => setAsking(false)}>
        <p>
          Version {dossier.version}, digest <code>{dossier.canonical_digest}</code>
        </p>
        <p>Effect: sandbox only. This is not an admission.</p>
        <TextArea label="Reason" hint="Recorded with your decision; required." maxLength={2000} value={reason} onChange={setReason} />
        <Checkbox checked={confirmed} onChange={setConfirmed}>
          {" "}
          I reviewed this version and I approve its export
        </Checkbox>
        <p>
          <Button
            disabledReason={
              !reason.trim() ? "Give a reason first." : confirmed ? undefined : "Tick the confirmation first."
            }
            onClick={approveAndExport}
          >
            Approve version {dossier.version}
          </Button>
        </p>
      </Dialog>
      <ActionFeedback action={action} />
      {exported ? (
        <Tech>
          <p>Exported content (canonical form):</p>
          <pre>{exported}</pre>
        </Tech>
      ) : null}
    </div>
  );
}
