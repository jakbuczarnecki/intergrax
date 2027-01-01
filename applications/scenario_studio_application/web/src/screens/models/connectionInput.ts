// What is typed for one provider, and the connection it stands for.
import type { Connection, DataClass } from "./words";

export interface ConnectionInput {
  name: string;
  provider: string;
  endpoint: string;
  keyReference: string;
  classes: readonly DataClass[];
  timeout: string;
  retries: string;
  tokens: string;
}

export const EMPTY: ConnectionInput = {
  name: "",
  provider: "",
  endpoint: "",
  keyReference: "",
  classes: [],
  timeout: "120",
  retries: "2",
  tokens: "1024",
};

const NAME = /^[a-z0-9][a-z0-9-]{0,39}$/;
const WHOLE = /^\d{1,6}$/;

/** Why the input cannot be sent yet; the service checks everything again. */
export function missing(input: ConnectionInput): string | undefined {
  if (!NAME.test(input.name)) {
    return "Give a name of lower-case letters, digits and hyphens.";
  }
  if (!input.provider) {
    return "Choose a provider.";
  }
  if (input.classes.length === 0) {
    return "Choose which data may be sent to it.";
  }
  if (![input.timeout, input.retries, input.tokens].every((value) => WHOLE.test(value))) {
    return "The limits are whole numbers.";
  }
  return undefined;
}

export const connectionOf = (input: ConnectionInput): Connection => ({
  connection_id: input.name,
  provider: input.provider,
  endpoint: input.endpoint.trim() || null,
  key_reference: input.keyReference.trim() || null,
  data_classes: [...input.classes],
  timeout_seconds: Number(input.timeout),
  max_retries: Number(input.retries),
  max_output_tokens: Number(input.tokens),
});
