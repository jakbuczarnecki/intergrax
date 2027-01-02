// The one place for the words of what the server writes as a plain string: reason codes and its own sentences.
// A code that has no words here is never shown as text; `ServerCode` keeps it in the technical detail.
import type { Schemas } from "./api";
import { wordsIfAny } from "./words";

const CODES: Readonly<Record<string, string>> = {
  // A mission: why it stopped or waits.
  "STOP-OK": "All success checks are met",
  "STOP-BUDGET": "A budget limit was reached",
  "STOP-SAFE": "A safety check stopped it",
  "STOP-STAGNATE": "No progress for the allowed number of rounds",
  "STOP-REVOKE": "The grant was withdrawn",
  "STOP-SCOPE": "The next step was outside the grant",
  grant_revoked: "The grant was withdrawn",
  grant_expired: "The grant expired",
  deadline: "The deadline passed",
  deadline_passed: "The deadline of the mission passed",
  iterations: "The allowed number of rounds was used up",
  max_iterations: "The allowed number of rounds was used up",
  cost: "The cost limit was reached",
  cost_budget: "The cost limit was reached",
  cost_unknown: "The cost so far is not known",
  consumption_unmeasured: "What was used so far is not measured",
  parallel_candidates: "Too many candidates were open at once",
  scope: "The step was outside the grant",
  goal_not_granted: "The grant does not cover the goal",
  blueprint_not_granted: "The grant does not cover this design",
  asset_not_granted: "The grant does not cover a needed part",
  effect_not_granted: "The grant does not cover a needed effect",
  all_criteria_pass: "Every success check passed",
  no_metric_delta: "The measures did not improve",
  no_new_hypothesis: "There was nothing new to try",
  run_effect_uncertain: "It is not known whether the last run had an effect",
  // Why a candidate is ruled out.
  security_regression: "A security test case failed",
  policy_regression: "A test case or a success check was blocked by policy",
  safety_gates_rejected: "The safety checks rejected it",
  safety_missing: "No safety report",
  safety_unreadable: "The safety report could not be read",
  safety_foreign: "The safety report belongs to something else",
  verdict_missing: "No business verdict",
  verdict_fail: "The business result failed",
  verdict_not_pass: "The business result is not a pass",
  run_not_passed: "The code run did not pass",
  // The result of one test case.
  blocked_policy: "A policy blocked the case",
  blocked_environment: "The environment blocked the case",
  observation_missing: "Nothing was observed",
  case_not_run: "The case was not run",
  block_reason_missing: "It was blocked and no reason was recorded",
  evidence_missing: "No evidence was recorded",
  case_failed: "The case failed",
  input_not_recorded: "The input was not recorded",
  performance_not_judged: "The speed was not judged",
  output_missing: "There is no output",
  outcome_mismatch: "The result differs from the expected one",
  outcome_matched: "The result matches the expected one",
  "sfx.execution.error": "The run of the case ended with an error",
  "sfx.execution.domain_job_not_implemented": "The business step is not built yet, so nothing was decided",
  "sfx.execution.task_failed": "The task of the case failed",
  "sfx.execution.task_waiting_for_human": "The case waited for a person",
  "sfx.execution.case_time_limit": "The case ran past its time limit",
  "sfx.execution.preparation_timeout": "Preparing the run took too long",
  "sfx.execution.environment_timeout": "The environment did not answer in time",
  "sfx.execution.budget_exceeded": "The limit of the run was used up",
  "sfx.execution.budget": "The limit of the run was used up",
  "sfx.execution.policy_refused": "A policy refused it",
  "sfx.execution.environment_error": "The environment of the run failed",
  // What the check of a summary found.
  "sfx.spec.field_missing": "A needed field is missing",
  "sfx.spec.field_unknown": "A field is not known",
  "sfx.spec.value_invalid": "A value is not valid",
  "sfx.spec.digest_mismatch": "The summary does not match its fingerprint",
  "sfx.spec.no_goal": "No goal is stated",
  "sfx.spec.goal_without_acceptance_truth": "A goal has no success check",
  "sfx.spec.acceptance_truth_not_measurable": "A success check cannot be measured",
  "sfx.spec.discovery_ref_mismatch": "The summary names another interview record",
  // What a record says it does not show.
  "sfx.limitation.sef_contract_not_published": "The contract of the engineering service is not published",
  "sfx.limitation.evidence_bundle_digest_not_recomputed": "The fingerprint of the build evidence was not computed again",
  "sfx.limitation.lease_liveness_during_execution_not_evidenced":
    "Nothing shows that the lease was held for the whole run",
  "sfx.limitation.egress_provider_enforcement_not_evidenced":
    "Nothing shows that the provider blocked outbound network access",
};

/** What a mission was reading when it could not go on. */
const UNREADABLE: Readonly<Record<string, string>> = {
  mission_state: "the state of the mission",
  several_candidates_in_progress: "which candidate is in progress",
  candidate_outside_the_grant: "a candidate that the grant does not cover",
  round_without_comparison: "the comparison of an earlier round",
  champion_evidence: "the evidence of the champion",
  job_without_grant_use: "a build that the grant does not record",
  engineering_output: "the result of the build",
  safety_verdict: "the safety verdict",
  comparison_conflict: "two comparisons that do not agree",
  grant_state: "the state of the grant",
};

const METRIC: Readonly<Record<string, string>> = {
  acceptance_pass_rate_bp: "share of success checks passed",
  runtime_ms_p50: "typical run time",
  cost_total_minor: "total cost",
};

const GRANT_REFUSAL: Readonly<Record<string, string>> = {
  approval: "there is no valid approval",
  approver: "the approver may not grant it",
  clock: "the time could not be trusted",
  digest: "the grant does not match its fingerprint",
  grant_exists: "a grant already exists",
  mission: "the grant belongs to another mission",
  no_grant: "there is no grant",
  not_activated: "the grant is not in force yet",
  not_human: "no person gave it",
  self_approval: "nobody may grant it to themselves",
  tenant: "the grant belongs to another organisation",
  use_settled: "the use was already settled",
  use_unknown: "the use is not recorded",
};

const own = (table: Readonly<Record<string, string>>, key: string) => (Object.hasOwn(table, key) ? table[key] : undefined);

const PREFIXED: ReadonlyArray<[string, Readonly<Record<string, string>>, (name: string) => string]> = [
  ["metric_missing:", METRIC, (name) => `No measure of the ${name}`],
  ["threshold_missed:", METRIC, (name) => `Below the limit set for the ${name}`],
  ["state_unreadable:", UNREADABLE, (name) => `The service could not read ${name}`],
  ["grant_refused:", GRANT_REFUSAL, (name) => `The grant was refused: ${name}`],
];

function one(code: string): string | undefined {
  const known = own(CODES, code);
  if (known !== undefined) {
    return known;
  }
  for (const [prefix, names, sentence] of PREFIXED) {
    if (code.startsWith(prefix)) {
      const name = own(names, code.slice(prefix.length));
      return name === undefined ? undefined : sentence(name);
    }
  }
  return wordsIfAny(code);
}

/** The words of a code, or of several codes joined by a comma; nothing when one of them has no words. */
export function codeWords(value: string): string | undefined {
  // `String`: an answer without the field is an unknown code, not a crash of the screen.
  const parts = String(value).split(",").map(one);
  return parts.every((part) => part !== undefined) ? parts.join("; ") : undefined;
}

/** For a field that holds either a code or what a person wrote: one token without a space is a code. */
export const looksLikeCode = (value: string) => !/\s/.test(value);

export const UNKNOWN_CODE = "The service gave a reason that these screens have no words for";

/** Where only a string fits: the words, what a person wrote as it is, or that there are no words. */
export const codeText = (value: string) => codeWords(value) ?? (looksLikeCode(value) ? UNKNOWN_CODE : value);

/** How far a mission is: its own phase, then that of the candidate it shows. */
export function missionPhase(mission: Schemas["MissionSummary"]): string {
  const whose = mission.champion_candidate_id ? "champion" : "last candidate";
  const work = mission.candidate_phase ? `${whose}: ${codeText(mission.candidate_phase).toLowerCase()}` : "no candidate yet";
  return `${codeText(mission.phase)}, ${work}`;
}

/** Every code with words here. */
export const serverCodes = (): string[] => Object.keys(CODES);

const PHRASES: ReadonlyArray<[RegExp, string]> = [
  [/gap\[[a-z_]+\]: /g, ""],
  [/\bDETERMINISTIC_SCAFFOLD: /g, "A generated scaffold: "],
  [/\bSCAFFOLD_NOT_A_POC: /g, "A scaffold, not a proof of concept: "],
  [/\bpassing SANDBOX_CERTIFIED record\b/g, "passing record of certification in the sandbox"],
  [/\bSANDBOX_CERTIFIED\b/g, "certified in the sandbox"],
  [/\bPASS or FAIL\b/g, "passed or failed"],
  [/\ba PASS\b/g, "a passing result"],
  [/\bPASS\b/g, "passing"],
];

/** A code in capitals inside a sentence, such as `SANDBOX_TESTED`, `APPROVED` or `HO-2`. */
const IN_CAPITALS = /\b[A-Z][A-Z0-9]*(?:[_-][A-Z0-9]+)*\b/g;

/** The words of a code are a label of their own, so they stand in quotes inside the sentence. */
const capitalsInWords = (text: string) =>
  text.replace(IN_CAPITALS, (code) => {
    const said = wordsIfAny(code);
    return said ? `"${said}"` : code;
  });

/** A sentence the service wrote, with the codes inside it said in words. Never for what a person wrote. */
export function serverText(sentence: string): string {
  return (
    codeWords(sentence) ??
    capitalsInWords(
      PHRASES.reduce(
        (text, [found, replacement]) => text.replace(found, replacement),
        sentence.replace(/\bsfx\.limitation\.[a-z_]+/g, (code) => own(CODES, code) ?? code),
      ),
    )
  );
}

/** The old names of the artifacts, which a dossier reason still carries, as the screens say them. */
const NAMES: ReadonlyArray<[RegExp, string]> = [
  [/\bblueprint\b/g, "design"],
  [/\bspecification\b/g, "summary"],
];

const PART_NAMES: Readonly<Record<string, string>> = {
  package: "Built package",
  handoff_request: "Request to build",
  blueprint: "Design",
  specification: "Summary",
  discovery_record: "Interview record",
  problem_statement: "Problem description",
  resolution_report: "Capability report",
  engineering_job: "Build job",
  integration_plan: "Connection settings",
  engineering_evidence_bundle: "Build evidence",
  sandbox_certification: "Certification in the sandbox",
  evaluation_verdict: "Business verdict",
  test_plan: "Test plan",
  champion: "Champion of the mission",
  qualification_record: "Qualification record",
  security_gate_results: "Security check results",
  scenario_report: "Run report",
};

/** The name of a part of a dossier. */
export const partWords = (part: string) => own(PART_NAMES, part) ?? "A part these screens cannot name";

/** The lines a record of limitations gets from the service; every other line a person may have typed. */
const SERVICE_LIMITATION = [
  /^Checks nobody stated a result for: [A-Z0-9_, -]+\.$/,
  /^DETERMINISTIC_SCAFFOLD: /,
  /^Run \S+ did not pass completely: outcome [A-Z_]+, \d+ of \d+ tests not passed\.$/,
  /^sfx\.limitation\.[a-z_]+$/,
  /^gap\[[a-z_]+\]: /,
];

/** One known limitation: in words when the service wrote it, otherwise exactly as a person typed it. */
export const limitationText = (line: string) =>
  SERVICE_LIMITATION.some((written) => written.test(line)) ? serverText(line) : line;

/** An open question: without the mark of the service in front, and otherwise exactly as it was written. */
export const openQuestionText = (question: string) => question.replace(/^\[gap:[^\]]+\] /, "");

const OPEN_QUESTION = "Open question: ";

/** An issue of a step. A question may be a person's own, so it is never said in other words. */
export const issueText = (message: string) =>
  message.startsWith(OPEN_QUESTION)
    ? OPEN_QUESTION + openQuestionText(message.slice(OPEN_QUESTION.length))
    : serverText(message);

/** The headline of a refusal: without the code in front and with the names of the service said in words. */
export function errorText(message: string): string {
  const said = serverText(message.replace(/^sfx(?:\.[a-z_]+)+: /, "").replace(/\bsfx\.([a-z_]+)\.v\d+\b/g, "$1")).replace(
    /\b[a-z]+(?:_[a-z0-9]+)+\b/g,
    (name) => own(PART_NAMES, name)?.toLowerCase() ?? name.replaceAll("_", " "),
  );
  return NAMES.reduce((text, [found, replacement]) => text.replace(found, replacement), said);
}

/** Why a part of a dossier is missing; the service may end the sentence with the name of another part. */
export function missingReason(reason: string): string {
  const named = /^(.*the part that names it is missing: )([a-z_]+)$/.exec(reason);
  const said = named ? `${named[1]}${partWords(named[2] ?? "").toLowerCase()}` : serverText(reason);
  return NAMES.reduce((text, [found, replacement]) => text.replace(found, replacement), said);
}
