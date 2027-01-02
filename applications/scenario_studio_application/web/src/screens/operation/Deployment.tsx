// One deployment: its schedule, its stops, and the two ways to halt it.
import { useState } from "react";
import { DescriptionList, Term } from "../../components/DescriptionList";
import { SelectField } from "../../components/SelectField";
import { StatusChip } from "../../components/StatusChip";
import { operationTexts } from "../../language/catalog/screens/operation";
import { useLanguage, useTexts } from "../../language/context";
import { formatDuration, formatMinorUnits, formatNumber } from "../../language/format";
import type { Schemas } from "../shared/api";
import { ConfirmAction } from "../shared/ConfirmAction";
import { Incidents, type Incident } from "./Incidents";

export type Schedule = Schemas["DiagnosisSchedule"];

interface Props {
  deploymentId: string;
  schedule: Schedule | undefined;
  incidents: readonly Incident[];
  onStop: () => void;
  onSuspend: (cause: string) => void;
}

export function Deployment({ deploymentId, schedule, incidents, onStop, onSuspend }: Props) {
  const t = useTexts(operationTexts);
  const { language } = useLanguage();
  const [cause, setCause] = useState("");
  const held = incidents.some((incident) => !incident.resumption);
  const blocked = held ? t.already : undefined;
  const choices = Object.entries(t.causes).filter(([code]) => code !== "diagnosis-stopped");
  return (
    <section aria-label={`${t.deployment} ${deploymentId}`} className="panel">
      <h2>
        {t.deployment} <code>{deploymentId}</code>
      </h2>
      <p>
        <StatusChip tone={held ? "danger" : "ok"} label={held ? t.suspended : t.running} />
      </p>
      {schedule ? (
        <>
          <h3>{t.schedule}</h3>
          <DescriptionList>
            <Term name={t.limits.version}>{schedule.package.package_version}</Term>
            <Term name={t.limits.starts}>{formatNumber(language, schedule.limits.max_starts)}</Term>
            <Term name={t.limits.window}>{formatDuration(language, schedule.limits.window_seconds)}</Term>
            <Term name={t.limits.cost}>
              {formatMinorUnits(language, schedule.limits.cost_per_start_minor_units, schedule.limits.currency)}
            </Term>
            <Term name={t.limits.budget}>
              {formatMinorUnits(language, schedule.limits.cost_budget_minor_units, schedule.limits.currency)}
            </Term>
            <Term name={t.limits.by}>{schedule.created_by.principal_id}</Term>
            <Term name={t.limits.approver}>{schedule.approval.approver.principal_id}</Term>
          </DescriptionList>
          <p className="muted">{t.costNote}</p>
        </>
      ) : (
        <p>{t.noSchedule}</p>
      )}
      <Incidents incidents={incidents} />
      {held ? <p className="muted">{t.resume}</p> : null}
      {schedule ? (
        <p>
          <ConfirmAction
            label={t.stop.button}
            authority="L2"
            title={t.stop.title}
            confirm={t.stop.confirm}
            disabledReason={blocked}
            onConfirm={onStop}
          >
            <p>{t.stop.text(deploymentId)}</p>
          </ConfirmAction>
        </p>
      ) : null}
      {held ? null : (
        <SelectField
          label={t.suspend.cause}
          value={cause}
          options={[["", t.suspend.choose], ...choices]}
          onChange={setCause}
        />
      )}
      <p>
        <ConfirmAction
          label={t.suspend.button}
          authority="L1"
          title={t.suspend.title}
          confirm={t.suspend.confirm}
          disabledReason={blocked ?? (cause ? undefined : t.suspend.missing)}
          onConfirm={() => onSuspend(cause)}
        >
          <p>{t.suspend.text(deploymentId)}</p>
        </ConfirmAction>
      </p>
    </section>
  );
}
