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
  /** A new token for the same person and workspace; `false` when it names another person. Nothing is sent again by itself. */
  renew: (token: string) => boolean;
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

/** Whom a readable token names; only the service verifies it. An unreadable token names nobody. */
function personOf(token: string | null): string | undefined {
  try {
    const part = (token ?? "").split(".")[1] ?? "";
    const claims = JSON.parse(atob(part.replaceAll("-", "+").replaceAll("_", "/"))) as { iss?: unknown; sub?: unknown };
    return typeof claims.sub === "string" ? JSON.stringify([claims.iss, claims.sub]) : undefined;
  } catch {
    return undefined;
  }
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
    const [before, now] = [personOf(vault.read()), personOf(token)];
    if (!token || (before !== undefined && before !== now)) {
      return false;
    }
    vault.write(token);
    setExpired(false);
    setRenewals((count) => count + 1);
    return true;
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
