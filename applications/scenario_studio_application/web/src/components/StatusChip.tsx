export type Tone = "ok" | "warning" | "danger" | "info" | "neutral";

// State is never colour alone: every tone has a mark and a text (UX section 8).
const MARKS: Record<Tone, string> = { ok: "✓", warning: "!", danger: "✕", info: "i", neutral: "–" };

export function StatusChip({ tone, label, markInText }: { tone: Tone; label: string; markInText?: boolean }) {
  return (
    <span className={`chip tone-${tone}`}>
      {/* With `markInText` the mark is read with the label, as one text. */}
      {markInText ? (
        `${MARKS[tone]} ${label}`
      ) : (
        <>
          <span aria-hidden="true">{MARKS[tone]}</span> {label}
        </>
      )}
    </span>
  );
}
