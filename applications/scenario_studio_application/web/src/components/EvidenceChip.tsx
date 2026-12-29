/** A number or claim names its evidence; without one it says so (UX DP-8). */
export function EvidenceChip({ reference, onOpen }: { reference?: string; onOpen?: (reference: string) => void }) {
  if (!reference) {
    return <span className="chip tone-warning">! No evidence</span>;
  }
  if (!onOpen) {
    return <span className="chip tone-info">Evidence: {reference}</span>;
  }
  return (
    <button type="button" className="chip tone-info" onClick={() => onOpen(reference)}>
      Evidence: {reference}
    </button>
  );
}
