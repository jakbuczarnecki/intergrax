import { useState, type FormEvent } from "react";
import { Button } from "../components/Button";
import { Field } from "../components/Field";
import { useSession } from "./session";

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
        <Field label="Access token">
          {(control) => (
            <input
              {...control}
              type="password"
              autoComplete="off"
              spellCheck={false}
              value={token}
              onChange={(event) => setToken(event.target.value)}
            />
          )}
        </Field>
        <Field label="Workspace ID" hint="Sent with every call.">
          {(control) => (
            <input {...control} type="text" value={workspace} onChange={(event) => setWorkspace(event.target.value)} />
          )}
        </Field>
        <Button type="submit" disabledReason={token.trim() ? undefined : "Enter an access token."}>
          Sign in
        </Button>
      </form>
    </section>
  );
}
