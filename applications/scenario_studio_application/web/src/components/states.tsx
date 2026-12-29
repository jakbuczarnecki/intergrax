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
  return (
    <p role="status" className="muted">
      Loading {label}…
    </p>
  );
}
