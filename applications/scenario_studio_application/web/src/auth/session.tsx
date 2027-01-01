// Sign-in state. The token lives in this component's memory only: a reload signs out.
import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react";
import { createClient, type SfxClient } from "../api/client";

export interface Session {
  signedIn: boolean;
  /** Workspace entered at sign-in; API v1 takes it on every call. */
  workspace: string;
  /** The server refused the token; the screens and what was typed in them stay. */
  expired: boolean;
  /** How often a new token was given; a read the old token was refused for runs again. */
  renewals: number;
  client: SfxClient;
  signIn: (token: string, workspace: string) => void;
  /** A new token for the same person and workspace. Nothing is sent again by itself. */
  renew: (token: string) => void;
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
  const [expired, setExpired] = useState(false);
  const [renewals, setRenewals] = useState(0);
  const [client] = useState(() =>
    createClient({
      getToken: vault.read,
      // A late answer to the token before this one says nothing about the current one.
      onRejected: (token) => setExpired((known) => known || token === vault.read()),
    }),
  );

  const signIn = useCallback((value: string, workspaceId: string) => {
    const token = value.trim() || null;
    vault.write(token);
    setWorkspace(workspaceId.trim());
    setExpired(false);
    setSignedIn(token !== null);
  }, [vault]);
  const renew = useCallback((value: string) => {
    const token = value.trim();
    if (token) {
      vault.write(token);
      setExpired(false);
      setRenewals((count) => count + 1);
    }
  }, [vault]);
  const signOut = useCallback(() => {
    vault.write(null);
    setWorkspace("");
    setExpired(false);
    setSignedIn(false);
  }, [vault]);

  const session = useMemo(
    () => ({ signedIn, workspace, expired, renewals, client, signIn, renew, signOut }),
    [signedIn, workspace, expired, renewals, client, signIn, renew, signOut],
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
