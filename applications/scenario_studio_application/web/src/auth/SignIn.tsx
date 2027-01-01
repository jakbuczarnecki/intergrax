import { useState, type FormEvent } from "react";
import { Button } from "../components/Button";
import { TextField } from "../components/TextField";
import { useSession } from "./session";
import { TokenField } from "./TokenField";

export function SignIn() {
  const { signIn } = useSession();
  const [token, setToken] = useState("");
  const [workspace, setWorkspace] = useState("");

  function submit(event: FormEvent) {
    event.preventDefault();
    signIn(token, workspace);
  }

  return (
    <section aria-labelledby="sign-in-title" className="panel">
      <h1 id="sign-in-title">Sign in</h1>
      <p>
        The token is kept in memory only and is checked by the server on the first call. Reloading the page signs you
        out.
      </p>
      <form onSubmit={submit} noValidate>
        <TokenField value={token} onChange={setToken} />
        <TextField label="Workspace ID" hint="Sent with every call." type="text" value={workspace} onChange={setWorkspace} />
        <Button type="submit" disabledReason={token.trim() ? undefined : "Enter an access token."}>
          Sign in
        </Button>
      </form>
    </section>
  );
}
