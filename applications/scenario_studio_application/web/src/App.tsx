import { Route, Routes } from "react-router";
import { useSession } from "./auth/session";
import { SignIn } from "./auth/SignIn";
import { Catalog } from "./screens/catalog/Catalog";
import { DraftProvider } from "./screens/common-c/drafts";
import { NewScenario } from "./screens/describe/Describe";
import { Home } from "./screens/home/Home";
import { Resume } from "./screens/resume/Resume";
import { DossierRoute, TimelineRoute } from "./screens/routesD";
import { NotBuilt, NotFound } from "./screens/NotBuilt";
import { GlobalBar } from "./shell/GlobalBar";
import { ScenarioShell } from "./shell/ScenarioShell";

export function App() {
  const { signedIn } = useSession();
  return (
    // Signing out drops everything typed and remembered.
    <DraftProvider key={String(signedIn)}>
      <a className="skip-link" href="#main">
        Skip to main content
      </a>
      <GlobalBar />
      <main id="main" tabIndex={-1}>
        {/* Signing in replaces the content and keeps the address, so a deep link survives it. */}
        {signedIn ? (
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/new" element={<NewScenario />} />
            <Route path="/approvals" element={<NotBuilt name="Approval inbox" />} />
            <Route path="/catalog" element={<Catalog />} />
            <Route path="/help" element={<NotBuilt name="Help" />} />
            <Route path="/scenarios/:scenarioId" element={<Resume />} />
            <Route path="/scenarios/:scenarioId/:step" element={<ScenarioShell />} />
            <Route path="/scenarios/:scenarioId/:step/v/:version" element={<ScenarioShell />} />
            <Route path="/scenarios/:scenarioId/dossier" element={<DossierRoute />} />
            <Route path="/scenarios/:scenarioId/timeline" element={<TimelineRoute />} />
            <Route path="*" element={<NotFound />} />
          </Routes>
        ) : (
          <SignIn />
        )}
      </main>
    </DraftProvider>
  );
}
