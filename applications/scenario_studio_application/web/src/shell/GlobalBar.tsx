import { NavLink } from "react-router";
import { useSession } from "../auth/session";
import { Button } from "../components/Button";

export function GlobalBar() {
  const { signedIn, workspace, signOut } = useSession();
  return (
    <header className="global-bar">
      <strong>Scenario Studio (LAB)</strong>
      <nav aria-label="Main">
        <NavLink to="/" end>
          Scenarios
        </NavLink>
        <NavLink to="/approvals">Approval inbox</NavLink>
        <NavLink to="/catalog">Catalog</NavLink>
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
          <Button onClick={signOut}>Sign out</Button>
        </>
      ) : (
        <span className="muted">Not signed in</span>
      )}
    </header>
  );
}
