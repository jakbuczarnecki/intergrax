import { type Carried, type Names } from "../shared/CarriedOver";
import type { Blueprint, Resolution, Specification } from "../shared/types";
import type { Schemas } from "../shared/api";
import { designScreenTexts } from "../../language/catalog/screens/design";
import { designWordsIn } from "../shared/designWords";
import { label } from "../shared/words";
import type { Language } from "../../language/language";

export type How = "" | Schemas["CapabilityClaim"]["resolution"];

export type Kind = "" | Schemas["CapabilityKind"];

export type Stage = Schemas["BlueprintAgent"]["lifecycle_state"];

export type Effect = Schemas["AllowedTool"]["side_effect"];

export interface Claim {
  how: How;
  kind: Kind;
  name: string;
  source: string;
  settings: string;
  evidence: string | null;
}

export interface Agent {
  id: string;
  role: string;
  stage: Stage;
}

export interface Tool {
  id: string;
  effect: Effect;
}

interface Input {
  claims: Record<string, Claim>;
  agents: Agent[];
  tools: Tool[];
}

export interface Form extends Input {
  /** The versions of the summary and the design the person started from. */
  base: { specification: number; design: number };
  /** The input as it was then. */
  from: { input: Input; names: Names };
  /** The language the names of `from` are worded in. */
  language: Language;
  /** Set when the person took the input over to a newer version. */
  carried?: Carried[];
}

export const NONE: Claim = { how: "", kind: "", name: "", source: "", settings: "", evidence: null };

export const HOWS = ["NEW_REQUIRED", "REUSE_AS_IS", "REUSE_WITH_CONFIGURATION", "EXTEND"] as const;

export const KINDS = ["agent", "skill", "tool"] as const;

export const STAGES = ["experimental", "development", "candidate", "staging"] as const;

export const howWords = (language: Language, how: string) => label(designWordsIn(language).REUSE[how] ?? how);

/** One part of the form in words. */
export function toldIn(language: Language) {
  const t = designScreenTexts[language];
  const { effectWords } = designWordsIn(language);
  return (part: string, value: unknown): string => {
    if (part === "agents") {
      const stage = (item: Agent) => t.stage[item.stage as (typeof STAGES)[number]] ?? item.stage;
      return (value as Agent[]).map((item) => `${item.id}: ${item.role}, ${stage(item)}`).join("; ") || t.none;
    }
    if (part === "tools") {
      return (value as Tool[]).map((item) => `${item.id}: ${effectWords(item.effect)}`).join("; ") || t.none;
    }
    const claim = (value as Claim | undefined) ?? NONE;
    const how = claim.how ? howWords(language, claim.how) : t.notDecided;
    if (!reuses(claim)) {
      return how;
    }
    const name = [claim.kind ? t.kind[claim.kind] : "", claim.name.trim()].filter(Boolean).join(" ");
    const settings = claim.how === "REUSE_WITH_CONFIGURATION" ? claim.settings.trim() : "";
    return [how, name, claim.source.trim() && t.source(claim.source.trim()), settings && t.settings(settings)]
      .filter(Boolean)
      .join("; ");
  };
}

/** A later version starts from what the previous design and its capability report say; a first one from nothing. */
export function start(
  specification: Specification,
  previous: { blueprint: Blueprint; report: Resolution } | null,
  language: Language,
): Form {
  const base = { specification: specification.version, design: previous?.blueprint.version ?? 0 };
  const input = inputOf(previous);
  const t = designScreenTexts[language];
  const claims = Object.fromEntries(designWordsIn(language).statementsOf(specification));
  return { base, language, from: { input, names: { claims, agents: t.agents, tools: t.tools } }, ...input };
}

function inputOf(previous: { blueprint: Blueprint; report: Resolution } | null): Input {
  if (!previous) {
    return { claims: {}, agents: [], tools: [] };
  }
  const { blueprint, report } = previous;
  const claims: Record<string, Claim> = {};
  for (const row of report.resolutions) {
    if (row.resolution === "UNRESOLVED") {
      continue;
    }
    const [kind = "", source = "", ...name] = row.capability_id?.split(":") ?? [];
    claims[row.requirement_id] = {
      how: row.resolution as How,
      kind: kind as Kind,
      source,
      name: name.join(":"),
      settings:
        blueprint.capability_bindings.find((item) => item.requirement_id === row.requirement_id)?.configuration_ref ?? "",
      evidence: row.evidence_ref,
    };
  }
  return {
    claims,
    agents: blueprint.agents.map((item) => ({ id: item.agent_id, role: item.role, stage: item.lifecycle_state })),
    tools: blueprint.tool_allowlist.map((item) => ({ id: item.tool_id, effect: item.side_effect })),
  };
}

export const reuses = (claim: Claim) => claim.how !== "" && claim.how !== "NEW_REQUIRED";

export function claimBody(requirement: string, claim: Claim): Schemas["CapabilityClaim"] {
  const reused = reuses(claim);
  return {
    requirement_id: requirement,
    resolution: claim.how as Schemas["CapabilityClaim"]["resolution"],
    kind: reused && claim.kind ? claim.kind : null,
    logical_id: reused ? claim.name.trim() || null : null,
    source_id: reused ? claim.source.trim() || null : null,
    evidence_ref: claim.evidence,
  };
}
