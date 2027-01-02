import { shellTexts } from "./language/catalog/shell";
import { useTexts } from "./language/context";
import { Route, Routes } from "react-router";
import { useSession } from "./auth/session";
import { SignIn } from "./auth/SignIn";
import { SignInAgain } from "./auth/SignInAgain";
import { Catalog } from "./screens/catalog/Catalog";
import { CustomerMap } from "./screens/customer-map/CustomerMap";
import { NextStep } from "./screens/next-step/NextStep";
import { ApprovalDetail, Inbox } from "./screens/approvals/Inbox";
import { DraftProvider } from "./screens/shared/drafts";
import { NewScenario } from "./screens/describe/Describe";
import { Help } from "./screens/help/Help";
import { Home } from "./screens/home/Home";
import { LanguageModels } from "./screens/models/Models";
import { RegisterScreen } from "./screens/register/RegisterScreen";
import { CustomerModel } from "./screens/customerModel/CustomerModel";
import { Opportunities } from "./screens/opportunities/Opportunities";
import { Resume } from "./screens/resume/Resume";
import { CockpitRoute, DossierRoute, MeasurementRoute, MonitoringRoute, OperationRoute, PathRoute, ProposalRoute, ResultsRoute, TimelineRoute } from "./shell/screensD";
import { NotFound } from "./screens/NotBuilt";
import { GlobalBar } from "./shell/GlobalBar";
import { ScenarioShell } from "./shell/ScenarioShell";

export function App() {
  const { signedIn } = useSession();
  const t = useTexts(shellTexts);
  return (
    // Signing out drops everything typed and remembered.
    <DraftProvider key={String(signedIn)}>
      <a className="skip-link" href="#main">
        {t.skipToContent}
      </a>
      <GlobalBar />
      <SignInAgain />
      <main id="main" tabIndex={-1}>
        {/* Signing in replaces the content and keeps the address, so a deep link survives it. */}
        {signedIn ? (
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/new" element={<NewScenario />} />
            <Route path="/approvals" element={<Inbox />} />
            <Route path="/approvals/:scenarioId/v/:version" element={<ApprovalDetail />} />
            <Route path="/catalog" element={<Catalog />} />
            <Route path="/map" element={<CustomerMap />} />
            <Route path="/next-steps" element={<NextStep />} />
            <Route path="/opportunities" element={<Opportunities />} />
            <Route path="/register" element={<RegisterScreen />} />
            <Route path="/customer-model" element={<CustomerModel />} />
            <Route path="/models" element={<LanguageModels />} />
            <Route path="/help" element={<Help />} />
            <Route path="/scenarios/:scenarioId" element={<Resume />} />
            <Route path="/scenarios/:scenarioId/:step" element={<ScenarioShell />} />
            <Route path="/scenarios/:scenarioId/:step/v/:version" element={<ScenarioShell />} />
            <Route path="/scenarios/:scenarioId/dossier" element={<DossierRoute />} />
            <Route path="/scenarios/:scenarioId/path" element={<PathRoute />} />
            <Route path="/scenarios/:scenarioId/proposal" element={<ProposalRoute />} />
            <Route path="/scenarios/:scenarioId/measurement" element={<MeasurementRoute />} />
            <Route path="/scenarios/:scenarioId/operation" element={<OperationRoute />} />
            <Route path="/scenarios/:scenarioId/monitoring" element={<MonitoringRoute />} />
            <Route path="/scenarios/:scenarioId/results" element={<ResultsRoute />} />
            <Route path="/scenarios/:scenarioId/timeline" element={<TimelineRoute />} />
            <Route path="/scenarios/:scenarioId/mission" element={<CockpitRoute />} />
            <Route path="*" element={<NotFound />} />
          </Routes>
        ) : (
          <SignIn />
        )}
      </main>
    </DraftProvider>
  );
}
