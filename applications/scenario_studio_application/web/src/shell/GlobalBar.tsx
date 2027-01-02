import { shellTexts } from "../language/catalog/shell";
import { useTexts } from "../language/context";
import { NavLink } from "react-router";
import { useSession } from "../auth/session";
import { Button } from "../components/Button";
import { useUnsavedInput } from "../screens/shared/drafts";
import { LanguageChoice } from "./LanguageChoice";

export function GlobalBar() {
  const { signedIn, workspace, signOut } = useSession();
  const unsaved = useUnsavedInput();
  const t = useTexts(shellTexts);
  const leave = () => {
    if (!unsaved || window.confirm(t.unsaved)) {
      signOut();
    }
  };
  return (
    <header className="global-bar">
      <strong>{t.product}</strong>
      <nav aria-label={t.mainNav}>
        <NavLink to="/" end>
          {t.scenarios}
        </NavLink>
        <NavLink to="/approvals">{t.approvalInbox}</NavLink>
        <NavLink to="/catalog">{t.catalog}</NavLink>
        <NavLink to="/map">{t.customerMap}</NavLink>
        <NavLink to="/next-steps">{t.nextStep}</NavLink>
        <NavLink to="/opportunities">{t.opportunities}</NavLink>
        <NavLink to="/register">{t.register}</NavLink>
        <NavLink to="/customer-model">{t.customerModel}</NavLink>
        <NavLink to="/models">{t.languageModels}</NavLink>
        <NavLink to="/help">{t.help}</NavLink>
      </nav>
      <LanguageChoice />
      {signedIn ? (
        <>
          <dl className="identity">
            <dt>{t.workspace}</dt>
            <dd>{workspace || t.noWorkspace}</dd>
            <dt>{t.identity}</dt>
            <dd>{t.identityFromToken}</dd>
          </dl>
          <Button onClick={leave}>{t.signOut}</Button>
        </>
      ) : (
        <span className="muted">{t.notSignedIn}</span>
      )}
    </header>
  );
}
