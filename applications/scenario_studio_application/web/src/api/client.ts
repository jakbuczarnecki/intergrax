// Typed transport of API v1: `POST /v1/sfx/<operation>`. No domain logic (ADR-SFX-003).
import { SfxError } from "./errors";
import type { paths } from "./schema.gen";

const PREFIX = "/v1/sfx/";

export type OperationName = {
  [P in keyof paths]: P extends `/v1/sfx/${infer Name}` ? Name : never;
}[keyof paths];

type Operation<N extends OperationName> = paths[`/v1/sfx/${N}` & keyof paths];

export type OperationBody<N extends OperationName> =
  Operation<N> extends { post: { requestBody: { content: { "application/json": infer Body } } } } ? Body : never;

export type OperationResult<N extends OperationName> =
  Operation<N> extends { post: { responses: { 200: { content: { "application/json": infer Result } } } } }
    ? Result
    : never;

export interface CallOptions {
  workspace?: string;
  signal?: AbortSignal;
}

export interface SfxClient {
  call<N extends OperationName>(
    operation: N,
    body: OperationBody<N>,
    options?: CallOptions,
  ): Promise<OperationResult<N>>;
}

export interface ClientConfig {
  /** Read on every call; the client keeps no copy. */
  getToken: () => string | null;
  /** The server no longer accepts this token (401). */
  onRejected?: (token: string) => void;
  fetch?: typeof fetch;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

/** Only the host's `sfx.error` is repeated; any other body is not echoed. */
function refusal(status: number, payload: unknown): SfxError {
  const error = isRecord(payload) ? payload["sfx.error"] : undefined;
  if (isRecord(error) && typeof error["code"] === "string" && typeof error["message"] === "string") {
    const pointer = typeof error["pointer"] === "string" ? error["pointer"] : "";
    return new SfxError(error["code"], error["message"], status, pointer);
  }
  return new SfxError("client.unexpected_response", "The server gave an answer this client cannot read.", status);
}

export function createClient(config: ClientConfig): SfxClient {
  return {
    async call<N extends OperationName>(operation: N, body: OperationBody<N>, options: CallOptions = {}) {
      const token = config.getToken();
      if (!token) {
        throw new SfxError("client.not_signed_in", "Sign in before using this function.", 0);
      }
      const query = options.workspace ? `?${new URLSearchParams({ workspace: options.workspace })}` : "";
      const send = config.fetch ?? fetch;
      let response: Response;
      try {
        response = await send(`${PREFIX}${operation}${query}`, {
          method: "POST",
          headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
          body: JSON.stringify(body),
          credentials: "omit",
          cache: "no-store",
          redirect: "error",
          ...(options.signal ? { signal: options.signal } : {}),
        });
      } catch {
        // The cause may quote the request, so it is dropped.
        throw new SfxError("client.network", "The server could not be reached.", 0);
      }
      let payload: unknown;
      try {
        payload = await response.json();
      } catch {
        payload = undefined;
      }
      if (response.status === 401) {
        config.onRejected?.(token);
      }
      if (!response.ok || payload === undefined) {
        throw refusal(response.status, payload);
      }
      return payload as OperationResult<N>;
    },
  };
}
