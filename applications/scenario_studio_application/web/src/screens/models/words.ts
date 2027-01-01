// Every text of the model configuration screen; no code of the contract reaches the person.
import type { Schemas } from "../shared/api";

export type Configuration = Schemas["ModelConfigurationView"];
export type Connection = Schemas["ModelConnection"];
export type Provider = Schemas["ModelProviderView"];
export type DataClass = Connection["data_classes"][number];
export type Purpose = Configuration["purposes"][number];
export type Change = Configuration["history"][number];
type Cause = NonNullable<Schemas["ModelTestView"]["cause"]>;

export const PURPOSE: Record<Purpose, string> = { DISCOVERY: "Interview: propose assumptions from your answers" };

export const DATA_CLASS: Record<DataClass, string> = {
  PUBLIC: "Public",
  INTERNAL: "Internal",
  CONFIDENTIAL: "Confidential",
  RESTRICTED: "Restricted",
};

export const SOURCE: Record<Configuration["effective"][number]["source"], string> = {
  CONFIGURATION: "Chosen here",
  HOST_ENVIRONMENT: "Set on the host, not chosen here",
  NONE: "No model is asked",
};

export const CHANGE: Record<Change["change"], string> = {
  CONNECTION_SET: "Provider stored",
  CONNECTION_REMOVED: "Provider removed",
  PURPOSE_ASSIGNED: "Models assigned",
  PURPOSE_UNASSIGNED: "Assignment removed",
};

export const CAUSE: Record<Cause, string> = {
  KEY_MISSING: "The key is missing: set it in the named variable or secret on the host.",
  DEPENDENCY_MISSING: "The host lacks the software of this provider: install the platform extra.",
  AUTHENTICATION: "The provider refused the key. Check the key behind the reference.",
  PERMISSION: "The key may not use this model.",
  MODEL_NOT_FOUND: "The provider has no such model. Check the model name.",
  CONNECTION: "The provider cannot be reached. Check the address and that the server runs.",
  TIMEOUT: "The provider did not answer in time. Check it or raise the time limit.",
  RATE_LIMIT: "The provider limits the calls. Try again later.",
  QUOTA_EXHAUSTED: "The quota of the provider account is used up.",
  OVERLOADED: "The provider is overloaded. Try again later.",
  SERVER_ERROR: "The provider failed. Try again later.",
  INVALID_REQUEST: "The provider refused the request. Check that the model supports chat.",
  UNKNOWN: "The test failed. The host log names the type of the failure.",
};

export const NEEDS_ADMIN = "Changing and testing need the administrator role of this workspace.";
