import { Navigate, Route, Routes, useParams } from "react-router";
import { useSession } from "./auth/session";
import { SignIn } from "./auth/SignIn";
import { Home } from "./screens/Home";
import { Catalog } from "./screens/catalog/Catalog";
import { DossierRoute, TimelineRoute } from "./screens/routesD";
import { NotBuilt, NotFound } from "./screens/NotBuilt";
import { GlobalBar } from "./shell/GlobalBar";
import { ScenarioShell } from "./shell/ScenarioShell";
import { stepPath } from "./shell/steps";

function FirstStep() {
  const { scenarioId = "" } = useParams();
  return <Navigate to={stepPath(scenarioId, "describe")} replace />;
}

export function App() {
  const { signedIn } = useSession();
  return (
    <>
      <a className="skip-link" href="#main">
        Skip to main content
      </a>
      <GlobalBar />
      <main id="main" tabIndex={-1}>
        {/* Signing in replaces the content and keeps the address, so a deep link survives it. */}
        {signedIn ? (
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/approvals" element={<NotBuilt name="Approval inbox" />} />
            <Route path="/catalog" element={<Catalog />} />
            <Route path="/help" element={<NotBuilt name="Help" />} />
            <Route path="/scenarios/:scenarioId" element={<FirstStep />} />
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
    </>
  );
}
