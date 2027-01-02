import { shellTexts } from "../../language/catalog/shell";

/** The English names, for the screens whose texts are not in the language catalog yet. */
const { step } = shellTexts.en;

/** The eleven lifecycle steps of UX section 3, in order; the slug is the deep-link segment. */
export const STEPS = [
  { slug: "describe", label: step.describe },
  { slug: "discover", label: step.discover },
  { slug: "understand", label: step.understand },
  { slug: "design", label: step.design },
  { slug: "configure", label: step.configure },
  { slug: "approve", label: step.approve },
  { slug: "build", label: step.build },
  { slug: "test", label: step.test },
  { slug: "run", label: step.run },
  { slug: "present", label: step.present },
  { slug: "improve", label: step.improve },
] as const;

export type StepSlug = (typeof STEPS)[number]["slug"];

export type StepStatus = "not_started" | "in_progress" | "done" | "blocked" | "invalidated";

export function findStep(slug: string | undefined) {
  return STEPS.find((step) => step.slug === slug);
}

export function stepPath(scenarioId: string, step: StepSlug): string {
  return `/scenarios/${encodeURIComponent(scenarioId)}/${step}`;
}
