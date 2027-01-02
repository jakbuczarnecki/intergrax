// One change between two versions of a summary or a design: the name of the part and both of its sides, in words.
import { ENTRY, partName } from "./summaryParts";
import { Fields } from "./record";
import { Tech } from "./parts";
import { label } from "./words";

/** The parts of a design, by the section the service compares them in; those of the goal are parts of the summary. */
const SECTION: Readonly<Record<string, string>> = {
  agent: "Agent",
  binding: "Platform part used",
  resolution: "How a need is met",
  tool: "Tool",
};

const SETTING: Readonly<Record<string, string>> = {
  scenario_slug: "Short name of the scenario",
  workspace_path: "Folder of the generated code",
  authority_level: "Level of action",
};

interface Change {
  section: string;
  key: string;
}

/** The changed part in words, and the ID of the entry when the part has several. */
function partOf({ section, key }: Change): { name: string; id?: string } {
  if (section === "goal" || section === "specification") {
    const [kind = "", ...rest] = key.split(":");
    return rest.length > 0 ? { name: ENTRY[kind] ?? label(kind), id: rest.join(":") } : { name: partName(key) };
  }
  const name = SECTION[section];
  return name ? { name, id: key } : { name: SETTING[key] ?? label(key) };
}

export function ChangedPart({ change }: { change: Change }) {
  const { name, id } = partOf(change);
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
  if (text === null) {
    return <>not there</>;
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
