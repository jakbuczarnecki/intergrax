// Unsaved input of this signed-in session, in memory only: it survives navigation, not reload or sign-out.
import { useCallback, useEffect, useState } from "react";

const drafts = new Map<string, unknown>();

export function clearDrafts() {
  drafts.clear();
}

function warn(event: BeforeUnloadEvent) {
  event.preventDefault();
}

/** `keep` is false for values the user may lose without harm; otherwise leaving the page is announced. */
export function useDraft<T>(key: string, initial: T): [T, (value: T) => void, boolean, () => void] {
  const [state, setState] = useState<{ key: string; value: T | undefined }>({
    key,
    value: drafts.get(key) as T | undefined,
  });
  const value = state.key === key ? state.value : (drafts.get(key) as T | undefined);

  const set = useCallback(
    (next: T) => {
      drafts.set(key, next);
      window.addEventListener("beforeunload", warn);
      setState({ key, value: next });
    },
    [key],
  );
  const discard = useCallback(() => {
    drafts.delete(key);
    setState({ key, value: undefined });
  }, [key]);
  const dirty = value !== undefined;

  useEffect(() => {
    if (drafts.size === 0) {
      window.removeEventListener("beforeunload", warn);
    }
  }, [dirty]);

  return [value ?? initial, set, dirty, discard];
}
