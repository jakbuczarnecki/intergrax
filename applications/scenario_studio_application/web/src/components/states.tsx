import { componentTexts } from "../language/catalog/components";
import { useTexts } from "../language/context";
import type { ReactNode } from "react";

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <section className="panel">
      <h2>{title}</h2>
      {children}
    </section>
  );
}

export function LoadingState({ label }: { label: string }) {
  const t = useTexts(componentTexts);
  return (
    <p role="status" className="muted">
      {t.loading(label)}
    </p>
  );
}
