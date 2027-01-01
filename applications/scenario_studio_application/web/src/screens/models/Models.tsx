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
import { NEEDS_ADMIN } from "./words";

export function LanguageModels() {
  const { workspace } = useSession();
  return (
    <section aria-label="Language models">
      <h1>Language models</h1>
      {workspace ? <Configured /> : <NeedsWorkspace />}
    </section>
  );
}

function Configured() {
  const models = useModels();
  return (
    <>
      <ActionFeedback action={models.action} banner />
      <Load state={models.configuration} label="the model configuration">
        {(view) => (
          <>
            {view.can_change ? null : <Banner tone="warning">{NEEDS_ADMIN}</Banner>}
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
