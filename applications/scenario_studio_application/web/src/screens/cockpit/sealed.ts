// The mission and grant operations are the only ones whose request must still name the tenant and carry its own digest:
// `services/registration.py` registers them without the server filling both in. When it does, delete this file.
/** RFC 8785 form of a request: plain JSON data only (no floats are sent by these screens). */
function canonical(value: unknown): string {
  if (Array.isArray(value)) {
    return `[${value.map(canonical).join(",")}]`;
  }
  if (typeof value === "object" && value !== null) {
    const record = value as Record<string, unknown>;
    const members = Object.keys(record)
      .sort()
      .map((key) => `${JSON.stringify(key)}:${canonical(record[key])}`);
    return `{${members.join(",")}}`;
  }
  return JSON.stringify(value);
}

/** Transport encoding, checked by the server; every field of the request must be present, null included. */
export async function seal<T extends object>(request: T): Promise<T & { canonical_digest: string }> {
  const bytes = new TextEncoder().encode(canonical(request));
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  const hex = Array.from(new Uint8Array(hash), (byte) => byte.toString(16).padStart(2, "0")).join("");
  return { ...request, canonical_digest: `sha256:${hex}` };
}
