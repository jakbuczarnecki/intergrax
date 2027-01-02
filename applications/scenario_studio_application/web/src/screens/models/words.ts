// The types of the model configuration screen and the words for its codes: none reaches the person.
import { modelScreenTexts } from "../../language/catalog/screens/models";
import { useTexts } from "../../language/context";
import type { Schemas } from "../shared/api";

export type Configuration = Schemas["ModelConfigurationView"];
export type Connection = Schemas["ModelConnection"];
export type Provider = Schemas["ModelProviderView"];
export type DataClass = Connection["data_classes"][number];
export type Purpose = Configuration["purposes"][number];
export type Change = Configuration["history"][number];
type Cause = NonNullable<Schemas["ModelTestView"]["cause"]>;

/** The texts of the chosen language, with the words for the codes of the contract, held complete by their types. */
export function useModelWords() {
  const texts = useTexts(modelScreenTexts);
  const PURPOSE: Record<Purpose, string> = texts.purposes;
  const DATA_CLASS: Record<DataClass, string> = texts.dataClass;
  const SOURCE: Record<Configuration["effective"][number]["source"], string> = texts.source;
  const CHANGE: Record<Change["change"], string> = texts.change;
  const CAUSE: Record<Cause, string> = texts.cause;
  return { texts, PURPOSE, DATA_CLASS, SOURCE, CHANGE, CAUSE };
}
