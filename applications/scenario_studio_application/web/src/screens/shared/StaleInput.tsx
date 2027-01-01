// What a form shows when the record it was started from has a newer version: the input is never dropped or sent over it
// without the person's decision.
import type { ReactNode } from "react";
import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { CarriedOver, type Carried } from "./CarriedOver";

interface StaleInputProps {
  stale: boolean;
  /** What changed, and that the input cannot go over it. */
  children: ReactNode;
  onKeep: () => void;
  /** Says what the person sees after the input is dropped. */
  discard: string;
  onDiscard: () => void;
  /** What an earlier decision to keep the input did to it. */
  carried?: Carried[] | undefined;
}

/** Why a button that would save over a newer version is not available. */
export const STALE_REASON = "Your input belongs to an older version.";

export function StaleInput({ stale, children, onKeep, discard, onDiscard, carried }: StaleInputProps) {
  return stale ? (
    <>
      <Banner tone="danger">{children}</Banner>
      <Button onClick={onKeep}>Keep my input and use the newer version</Button>
      <Button onClick={onDiscard}>{discard}</Button>
    </>
  ) : (
    <CarriedOver carried={carried} />
  );
}
