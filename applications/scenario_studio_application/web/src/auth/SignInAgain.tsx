import { authTexts } from "../language/catalog/auth";
import { useTexts } from "../language/context";
import { useState, type FormEvent } from "react";
import { Banner } from "../components/Banner";
import { Button } from "../components/Button";
import { useSession } from "./session";
import { TokenField } from "./TokenField";

/** Shown over the open screen when the server refuses the token, so nothing typed there is lost (UX 6.10). */
export function SignInAgain() {
  const { expired, workspace, renew } = useSession();
  const [token, setToken] = useState("");
  const [refused, setRefused] = useState(false);
  const t = useTexts(authTexts);
  if (!expired) {
    return null;
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    setToken("");
    setRefused(!renew(token));
  }

  return (
    <section id="sign-in-again" tabIndex={-1} aria-labelledby="sign-in-again-title" className="panel">
      <h2 id="sign-in-again-title">{t.again}</h2>
      <Banner tone="danger">{t.refusedByServer}</Banner>
      <p>{t.newToken(workspace)}</p>
      {refused ? (
        <Banner tone="danger">{t.otherPerson}</Banner>
      ) : null}
      <form onSubmit={submit} noValidate>
        <TokenField value={token} onChange={setToken} />
        <Button type="submit" disabledReason={token.trim() ? undefined : t.enterToken}>
          {t.continue}
        </Button>
      </form>
    </section>
  );
}
