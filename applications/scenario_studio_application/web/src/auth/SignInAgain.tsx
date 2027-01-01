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
      <h2 id="sign-in-again-title">Sign in again</h2>
      <Banner tone="danger">
        The server no longer accepts your token. What you typed on this page is kept, and nothing was sent again.
      </Banner>
      <p>
        Give a new token of the same person for {workspace ? <>workspace {workspace}</> : "the same workspace"}, then repeat
        what you did. If you are somebody else, sign out first: what was typed here is not yours.
      </p>
      {refused ? (
        <Banner tone="danger">
          This token does not name the person who was signed in, so it was not used. Sign out to start as somebody else.
        </Banner>
      ) : null}
      <form onSubmit={submit} noValidate>
        <TokenField value={token} onChange={setToken} />
        <Button type="submit" disabledReason={token.trim() ? undefined : "Enter an access token."}>
          Continue
        </Button>
      </form>
    </section>
  );
}
