// One change between two versions of a summary or a design: the name of the part and both of its sides, in words.
import { recordTexts } from "../../language/catalog/record";
import { useLanguage, useTexts } from "../../language/context";
import type { Language } from "../../language/language";
import { partsIn } from "./summaryParts";
import { Fields } from "./record";
import { Tech } from "./parts";
import { label } from "./words";

interface Change {
  section: string;
  key: string;
}

/** The changed part in words, and the ID of the entry when the part has several. */
function partOf({ section, key }: Change, language: Language): { name: string; id?: string } {
  const { ENTRY, partName } = partsIn(language);
  const sections: Readonly<Record<string, string>> = recordTexts[language].section;
  const settings: Readonly<Record<string, string>> = recordTexts[language].setting;
  if (section === "goal" || section === "specification") {
    const [kind = "", ...rest] = key.split(":");
    return rest.length > 0 ? { name: ENTRY[kind] ?? label(kind), id: rest.join(":") } : { name: partName(key) };
  }
  const name = sections[section];
  return name ? { name, id: key } : { name: settings[key] ?? label(key) };
}

export function ChangedPart({ change }: { change: Change }) {
  const { name, id } = partOf(change, useLanguage().language);
  return (
    <>
      {name}
      {id ? (
        <>
          {" "}
          <code>{id}</code>
        </>
      ) : null}
    </>
  );
}

/** One side of a change. The service sends it as JSON text; text that is no JSON is shown as it is. */
export function Side({ text, name }: { text: string | null; name?: string }) {
  const t = useTexts(recordTexts);
  if (text === null) {
    return <>{t.notThere}</>;
  }
  let value: unknown = text;
  try {
    value = JSON.parse(text);
  } catch {
    // Plain text is shown as it is.
  }
  const structured = typeof value === "object" && value !== null;
  return (
    <div className="user-text">
      <Fields value={value} {...(name === undefined ? {} : { name })} />
      {structured ? (
        <Tech>
          <code>{text}</code>
        </Tech>
      ) : null}
    </div>
  );
}
