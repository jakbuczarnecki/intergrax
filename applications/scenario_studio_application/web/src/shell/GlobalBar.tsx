import { NavLink } from "react-router";
import { useSession } from "../auth/session";
import { Button } from "../components/Button";
import { useUnsavedInput } from "../screens/shared/drafts";

export function GlobalBar() {
  const { signedIn, workspace, signOut } = useSession();
  const unsaved = useUnsavedInput();
  const leave = () => {
    if (!unsaved || window.confirm("You have input that is not saved. Sign out and lose it?")) {
      signOut();
    }
  };
  return (
    <header className="global-bar">
      <strong>Scenario Studio (LAB)</strong>
      <nav aria-label="Main">
        <NavLink to="/" end>
          Scenarios
        </NavLink>
        <NavLink to="/approvals">Approval inbox</NavLink>
        <NavLink to="/catalog">Catalog</NavLink>
        <NavLink to="/models">Language models</NavLink>
        <NavLink to="/help">Help</NavLink>
      </nav>
      {signedIn ? (
        <>
          <dl className="identity">
            <dt>Workspace</dt>
            <dd>{workspace || "none entered"}</dd>
            <dt>Tenant, principal, authority</dt>
            <dd>set by your token; not shown by the API</dd>
          </dl>
          <Button onClick={leave}>Sign out</Button>
        </>
      ) : (
        <span className="muted">Not signed in</span>
      )}
    </header>
  );
}
