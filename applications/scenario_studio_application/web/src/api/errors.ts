/** The one error type of an API call: the host's `sfx.error`, or a `client.*` code of this client. */
export class SfxError extends Error {
  readonly code: string;
  readonly pointer: string;
  /** HTTP status; 0 when no response exists. */
  readonly status: number;

  constructor(code: string, message: string, status: number, pointer = "") {
    super(message);
    this.name = "SfxError";
    this.code = code;
    this.status = status;
    this.pointer = pointer;
  }
}
