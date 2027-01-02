import { authTexts } from "../language/catalog/auth";
import { useTexts } from "../language/context";
import { useState, type FormEvent } from "react";
import { Button } from "../components/Button";
import { TextField } from "../components/TextField";
import { useSession } from "./session";
import { TokenField } from "./TokenField";

export function SignIn() {
  const t = useTexts(authTexts);
  const { signIn } = useSession();
  const [token, setToken] = useState("");
  const [workspace, setWorkspace] = useState("");

  function submit(event: FormEvent) {
    event.preventDefault();
    signIn(token, workspace);
  }

  return (
    <section aria-labelledby="sign-in-title" className="panel">
      <h1 id="sign-in-title">{t.signIn}</h1>
      <p>{t.kept}</p>
      <form onSubmit={submit} noValidate>
        <TokenField value={token} onChange={setToken} />
        <TextField label={t.workspaceId} hint={t.sentWithEveryCall} type="text" value={workspace} onChange={setWorkspace} />
        <Button type="submit" disabledReason={token.trim() ? undefined : t.enterToken}>
          {t.signIn}
        </Button>
      </form>
    </section>
  );
}
