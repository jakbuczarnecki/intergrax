import { useState } from "react";
import { Checkbox } from "../../components/Checkbox";
import { TextArea } from "../../components/TextArea";
import { Button } from "../../components/Button";
import { Dialog } from "../../components/Dialog";
import { latestOfKind, listArtifacts, type Scope } from "../shared/api";
import { useAction } from "../shared/hooks";
import { ActionFeedback, Tech } from "../shared/parts";
import { versionRef } from "../shared/authoring";
import { useTexts } from "../../language/context";
import { dossierScreenTexts } from "../../language/catalog/screens/dossier";
import { type Admission } from "./records";

export function Export({ scope, dossier }: { scope: Scope; dossier: Admission }) {
  const [asking, setAsking] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  const [reason, setReason] = useState("");
  const [exported, setExported] = useState<string>();
  const action = useAction();
  const t = useTexts(dossierScreenTexts);

  function approveAndExport() {
    setAsking(false);
    action.run(async () => {
      const artifacts = await listArtifacts(scope);
      const [current] = await latestOfKind<Admission>(scope, artifacts, "admission-dossier");
      if (current?.canonical_digest !== dossier.canonical_digest) {
        return {
          blocked: t.notApproved(dossier.version),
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
      return t.exported(dossier.version);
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
        {t.approveExport}
      </Button>
      <p className="muted">{t.approveHint}</p>
      <Dialog open={asking} title={t.approveTitle} onClose={() => setAsking(false)}>
        <p>
          {t.versionDigest(dossier.version)} <code>{dossier.canonical_digest}</code>
        </p>
        <p>{t.effect}</p>
        <TextArea label={t.reason} hint={t.reasonHint} maxLength={2000} value={reason} onChange={setReason} />
        <Checkbox checked={confirmed} onChange={setConfirmed}>
          {" "}
          {t.reviewedExport}
        </Checkbox>
        <p>
          <Button
            disabledReason={
              !reason.trim() ? t.giveReason : confirmed ? undefined : t.tickFirst
            }
            onClick={approveAndExport}
          >
            {t.approveVersion(dossier.version)}
          </Button>
        </p>
      </Dialog>
      <ActionFeedback action={action} />
      {exported ? (
        <Tech>
          <p>{t.exportedContent}</p>
          <pre>{exported}</pre>
        </Tech>
      ) : null}
    </div>
  );
}
