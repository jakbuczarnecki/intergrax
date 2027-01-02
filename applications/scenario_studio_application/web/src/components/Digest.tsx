import { componentTexts } from "../language/catalog/components";
import { useTexts } from "../language/context";
import { useState } from "react";

const HEAD = 19; // "sha256:" and twelve hex characters

/** A digest, shortened; the full value is shown while the control has focus or the pointer. */
export function Digest({ value }: { value: string }) {
  const t = useTexts(componentTexts);
  const [open, setOpen] = useState(false);
  const short = value.length > HEAD ? `${value.slice(0, HEAD)}…` : value;
  return (
    <button
      type="button"
      className="digest"
      aria-label={t.digest(value)}
      title={value}
      onFocus={() => setOpen(true)}
      onBlur={() => setOpen(false)}
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <code>{open ? value : short}</code>
    </button>
  );
}
