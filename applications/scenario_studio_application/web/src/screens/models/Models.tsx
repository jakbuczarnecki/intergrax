// The language models of this workspace: which are used, which providers exist, and the history.
import { useSession } from "../../auth/session";
import { Banner } from "../../components/Banner";
import { ActionFeedback, Load, NeedsWorkspace } from "../shared/parts";
import { AssignmentForm } from "./AssignmentForm";
import { ConnectionForm } from "./ConnectionForm";
import { Connections } from "./Connections";
import { EffectiveModels } from "./Effective";
import { History } from "./History";
import { useModels } from "./useModels";
import { useModelWords } from "./words";

export function LanguageModels() {
  const { workspace } = useSession();
  const { texts: t } = useModelWords();
  return (
    <section aria-label={t.title}>
      <h1>{t.title}</h1>
      {workspace ? <Configured /> : <NeedsWorkspace />}
    </section>
  );
}

function Configured() {
  const models = useModels();
  const { texts: t } = useModelWords();
  return (
    <>
      <ActionFeedback action={models.action} banner />
      <Load state={models.configuration} label={t.theConfiguration}>
        {(view) => (
          <>
            {view.can_change ? null : <Banner tone="warning">{t.needsAdmin}</Banner>}
            <EffectiveModels view={view} models={models} />
            <Connections view={view} models={models} />
            <ConnectionForm view={view} models={models} />
            <AssignmentForm view={view} models={models} />
            <History changes={view.history} />
          </>
        )}
      </Load>
    </>
  );
}
