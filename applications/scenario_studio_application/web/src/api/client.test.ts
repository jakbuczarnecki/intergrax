import { describe, expect, it, vi } from "vitest";
import { createClient } from "./client";
import { SfxError } from "./errors";

const answer = (status: number, body: string) =>
  vi.fn<typeof fetch>(async () => new Response(body, { status }));

const failure = (promise: Promise<unknown>) => promise.then(() => null, (error: unknown) => error as SfxError);

describe("API client", () => {
  it("posts to the operation with the token in the header only", async () => {
    const send = answer(200, '{"operation_id":"sfx.validate"}');
    const client = createClient({ getToken: () => "secret-token", fetch: send });

    await client.call("lifecycle_read", {} as never, { workspace: "workspace-a" });

    const [url, init] = send.mock.calls[0] ?? [];
    expect(url).toBe("/v1/sfx/lifecycle_read?workspace=workspace-a");
    expect(init?.method).toBe("POST");
    expect(init?.headers).toMatchObject({ Authorization: "Bearer secret-token" });
    expect(init?.credentials).toBe("omit");
  });

  it("sends nothing without a token", async () => {
    const send = answer(200, "{}");
    const client = createClient({ getToken: () => null, fetch: send });

    const error = await failure(client.call("lifecycle_read", {} as never));

    expect(error).toMatchObject({ code: "client.not_signed_in" });
    expect(send).not.toHaveBeenCalled();
  });

  it("maps sfx.error to the one error type", async () => {
    const body = '{"sfx.error":{"code":"sfx.persistence.conflict","message":"changed","pointer":"/a"}}';
    const client = createClient({ getToken: () => "t", fetch: answer(409, body) });

    const error = await failure(client.call("lifecycle_read", {} as never));

    expect(error).toBeInstanceOf(SfxError);
    expect(error).toMatchObject({ code: "sfx.persistence.conflict", message: "changed", pointer: "/a", status: 409 });
  });

  it.each([
    [422, '{"detail":[{"input":"echoed payload"}]}'],
    [200, "<html></html>"],
  ])("does not repeat an unreadable %i answer", async (status, body) => {
    const client = createClient({ getToken: () => "t", fetch: answer(status, body) });

    const error = await failure(client.call("lifecycle_read", {} as never));

    expect(error).toMatchObject({ code: "client.unexpected_response", status });
    expect((error as SfxError).message).not.toContain("echoed");
  });

  it("drops the cause of a network failure", async () => {
    const send = vi.fn<typeof fetch>(async () => {
      throw new TypeError("Bearer secret-token");
    });
    const client = createClient({ getToken: () => "secret-token", fetch: send });

    const error = await failure(client.call("lifecycle_read", {} as never));

    expect(error).toMatchObject({ code: "client.network", status: 0 });
    expect(JSON.stringify(error)).not.toContain("secret-token");
  });
});
