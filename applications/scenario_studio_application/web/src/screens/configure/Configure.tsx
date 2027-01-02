// SCR-06 Configure: what each connection is bound to. Secrets appear as references only.

import { useCallback, useState } from "react";
import { Link } from "react-router";
import { Banner } from "../../components/Banner";
import { StatusChip } from "../../components/StatusChip";
import { stepPath } from "../shared/steps";
import { NeedsWorkspace, Load, VersionLine } from "../shared/parts";
import { useLatest } from "../shared/hooks";
import { readLatest, readVersion } from "../shared/reads";
import { useScenario } from "../shared/scenario";
import type { Blueprint, IntegrationPlan, Specification } from "../shared/types";
import { Connection, Settings, type Records } from "./Settings";
import { configureScreenTexts } from "../../language/catalog/screens/configure";
import { useTexts } from "../../language/context";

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
  const t = useTexts(configureScreenTexts);

  return (
    <section className="panel">
      <h1>{t.title}</h1>
      {!door.workspace ? (
        <NeedsWorkspace />
      ) : (
        <Load retry={false} state={scenario} label={t.theScenario}>
          {() => (
            <Load retry={false} state={records} label={t.theSettings}>
              {(read) => {
                const plan = saved && (!read.plan || saved.version >= read.plan.version) ? saved : read.plan;
                const { blueprint, specification } = read;
                if (!blueprint || !specification) {
                  return (
                    <p>
                      {t.noDesign} <Link to={stepPath(scenarioId, "design")}>{t.seeDesign}</Link>
                    </p>
                  );
                }
                const required = specification.integrations_required;
                const outdated = plan !== null && plan.blueprint_ref.canonical_digest !== blueprint.canonical_digest;
                const find = (id: string) => plan?.integrations.find((item) => item.integration_id === id);
                return (
                  <>
                    <p>
                      <StatusChip tone="info" label={t.sandboxChip} /> {t.noProfile}
                    </p>
                    <p>{t.secrets}</p>
                    <VersionLine name={t.designName} record={blueprint} />
                    {plan ? <VersionLine name={t.settingsName} record={plan} /> : null}
                    {outdated ? (
                      <Banner tone="warning">
                        {t.outdated(plan.blueprint_ref.version, blueprint.version)}
                      </Banner>
                    ) : null}
                    <h2>{t.connections}</h2>
                    {required.length === 0 ? (
                      <p>{t.noSystem}</p>
                    ) : (
                      <>
                        {required.every((item) => find(item.integration_id)) ? (
                          <p>{t.allConnected}</p>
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
