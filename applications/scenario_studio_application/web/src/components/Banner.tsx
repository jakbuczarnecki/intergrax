import { componentTexts } from "../language/catalog/components";
import { useTexts } from "../language/context";
import type { ReactNode } from "react";
import type { Tone } from "./StatusChip";

export function Banner({ tone, children }: { tone: Tone; children: ReactNode }) {
  // Assertive for blocking errors only.
  return (
    <div className={`banner tone-${tone}`} role={tone === "danger" ? "alert" : "status"}>
      {children}
    </div>
  );
}

/** SFX-INV-01, for the build, test and run screens. */
export function GeneratedNotCertifiedBanner() {
  const t = useTexts(componentTexts);
  return (
    <Banner tone="warning">{t.generatedNotCertified}</Banner>
  );
}
