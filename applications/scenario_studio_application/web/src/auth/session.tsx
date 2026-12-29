// Sign-in state. The token lives in this component's memory only: a reload signs out.
import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react";
import { createClient, type SfxClient } from "../api/client";
import { clearDrafts } from "../screens/shared/drafts";

export interface Session {
  signedIn: boolean;
  /** Workspace entered at sign-in; API v1 takes it on every call. */
  workspace: string;
  client: SfxClient;
  signIn: (token: string, workspace: string) => void;
  signOut: () => void;
}

/** The token in a closure: never part of rendered state, of the context value or of browser storage. */
function createVault() {
  let token: string | null = null;
  return {
    read: () => token,
    write: (value: string | null) => {
      token = value;
    },
  };
}

const SessionContext = createContext<Session | null>(null);

export function SessionProvider({ children }: { children: ReactNode }) {
  const [vault] = useState(createVault);
  const [signedIn, setSignedIn] = useState(false);
  const [workspace, setWorkspace] = useState("");
  const [client] = useState(() => createClient({ getToken: vault.read }));

  const signIn = useCallback((value: string, workspaceId: string) => {
    const token = value.trim() || null;
    vault.write(token);
    setWorkspace(workspaceId.trim());
    setSignedIn(token !== null);
  }, [vault]);
  const signOut = useCallback(() => {
    vault.write(null);
    clearDrafts();
    setWorkspace("");
    setSignedIn(false);
  }, [vault]);

  const session = useMemo(
    () => ({ signedIn, workspace, client, signIn, signOut }),
    [signedIn, workspace, client, signIn, signOut],
  );
  return <SessionContext.Provider value={session}>{children}</SessionContext.Provider>;
}

export function useSession(): Session {
  const session = useContext(SessionContext);
  if (!session) {
    throw new Error("useSession needs a SessionProvider");
  }
  return session;
}
