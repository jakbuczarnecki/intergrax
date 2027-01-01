// SCR-06 Configure: what each connection is bound to. Secrets appear as references only.

import { useCallback, useState } from "react";
import { Link } from "react-router";
import { Banner } from "../../components/Banner";
import { StatusChip } from "../../components/StatusChip";
import { stepPath } from "../../shell/steps";
import { NeedsWorkspace, Load, VersionLine } from "../shared/parts";
import { useLatest } from "../shared/hooks";
import { readLatest, readVersion } from "../shared/reads";
import { useScenario } from "../shared/scenario";
import type { Blueprint, IntegrationPlan, Specification } from "../shared/types";
import { Connection, Settings, type Records } from "./Settings";

export function Configure() {
  const scenario = useScenario();
  const { door, scenarioId, data, reload } = scenario;
  const artifacts = data?.artifacts;
  const load = useCallback(async (): Promise<Records> => {
    const found = artifacts ?? [];
    const blueprint = await readLatest<Blueprint>(door, scenarioId, found, "blueprint");
    const ref = blueprint?.specification_ref;
    return {
      blueprint,
      specification: ref ? await readVersion<Specification>(door, scenarioId, ref.artifact_id, ref.version) : null,
      plan: await readLatest<IntegrationPlan>(door, scenarioId, found, "integration-plan"),
    };
  }, [door, scenarioId, artifacts]);
  const records = useLatest(artifacts ? load : undefined);
  const [saved, setSaved] = useState<IntegrationPlan>();

  return (
    <section className="panel">
      <h1>Configure</h1>
      {!door.workspace ? (
        <NeedsWorkspace />
      ) : (
        <Load retry={false} state={scenario} label="the scenario">
          {() => (
            <Load retry={false} state={records} label="the settings">
              {(read) => {
                const plan = saved && (!read.plan || saved.version >= read.plan.version) ? saved : read.plan;
                const { blueprint, specification } = read;
                if (!blueprint || !specification) {
                  return (
                    <p>
                      There is no design to configure yet. <Link to={stepPath(scenarioId, "design")}>See Design</Link>
                    </p>
                  );
                }
                const required = specification.integrations_required;
                const outdated = plan !== null && plan.blueprint_ref.canonical_digest !== blueprint.canonical_digest;
                const find = (id: string) => plan?.integrations.find((item) => item.integration_id === id);
                return (
                  <>
                    <p>
                      <StatusChip tone="info" label="Sandbox (LAB)" /> Profile and budgets: the service does not give
                      them to Studio.
                    </p>
                    <p>
                      Studio never asks for or holds a secret value, only a reference name. The value stays outside
                      Studio; the service does not report which secret store keeps it or who owns it. It also does not
                      report where a model runs or what data reaches it.
                    </p>
                    <VersionLine name="Design" record={blueprint} />
                    {plan ? <VersionLine name="Connection settings" record={plan} /> : null}
                    {outdated ? (
                      <Banner tone="warning">
                        These settings were saved for design version {plan.blueprint_ref.version}, not for version{" "}
                        {blueprint.version}. Save them again for the current design.
                      </Banner>
                    ) : null}
                    <h2>Connections</h2>
                    {required.length === 0 ? (
                      <p>The design connects to no system. Nothing needs to be set up.</p>
                    ) : (
                      <>
                        {required.every((item) => find(item.integration_id)) ? (
                          <p>Every system already has a test connection. Nothing is left open here.</p>
                        ) : null}
                        <ul>
                          {required.map((item) => (
                            <Connection key={item.integration_id} purpose={item.purpose} setup={find(item.integration_id)} />
                          ))}
                        </ul>
                        <Settings
                          records={{ ...read, plan }}
                          reload={reload}
                          onStored={(record) => {
                            setSaved(record);
                            reload();
                          }}
                        />
                      </>
                    )}
                  </>
                );
              }}
            </Load>
          )}
        </Load>
      )}
    </section>
  );
}
