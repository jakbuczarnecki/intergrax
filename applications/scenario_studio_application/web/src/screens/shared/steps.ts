/** The eleven lifecycle steps of UX section 3, in order; the slug is the deep-link segment. */
export const STEPS = [
  { slug: "describe", label: "Describe" },
  { slug: "discover", label: "Discover" },
  { slug: "understand", label: "Understand" },
  { slug: "design", label: "Design" },
  { slug: "configure", label: "Configure" },
  { slug: "approve", label: "Approve" },
  { slug: "build", label: "Build" },
  { slug: "test", label: "Test" },
  { slug: "run", label: "Run" },
  { slug: "present", label: "Present" },
  { slug: "improve", label: "Improve" },
] as const;

export type StepSlug = (typeof STEPS)[number]["slug"];

export type StepStatus = "not_started" | "in_progress" | "done" | "blocked" | "invalidated";

export function findStep(slug: string | undefined) {
  return STEPS.find((step) => step.slug === slug);
}

export function stepPath(scenarioId: string, step: StepSlug): string {
  return `/scenarios/${encodeURIComponent(scenarioId)}/${step}`;
}
