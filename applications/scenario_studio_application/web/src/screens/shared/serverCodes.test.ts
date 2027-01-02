// The codes the Python writers put into plain string fields; the contract does not list them, so they are listed here.
import { describe, expect, it } from "vitest";
import { codesIn } from "./serverCodes";
import { CHECK_IDS } from "./words";

const { codeText, codeWords, errorText, issueText, limitationText, missingReason, partWords, serverText, UNKNOWN_CODE } =
  codesIn("en");

const WRITTEN = [
  // evaluation/evaluator.py
  ..."blocked_policy blocked_environment observation_missing case_not_run block_reason_missing evidence_missing case_failed".split(" "),
  ..."input_not_recorded performance_not_judged output_missing outcome_mismatch outcome_matched".split(" "),
  "sfx.execution.error",
  "sfx.execution.domain_job_not_implemented",
  "sfx.execution.task_failed",
  "sfx.execution.task_waiting_for_human",
  "sfx.execution.case_time_limit",
  // candidates/selection.py and evidence.py
  ..."security_regression policy_regression safety_gates_rejected safety_missing safety_unreadable safety_foreign".split(" "),
  ..."verdict_missing verdict_fail verdict_not_pass run_not_passed".split(" "),
  "metric_missing:acceptance_pass_rate_bp",
  "threshold_missed:runtime_ms_p50",
  // mission/stops.py and driver.py
  ..."STOP-OK STOP-BUDGET STOP-SAFE STOP-STAGNATE STOP-REVOKE STOP-SCOPE grant_revoked grant_expired deadline".split(" "),
  ..."consumption_unmeasured max_iterations cost_unknown cost_budget goal_not_granted blueprint_not_granted".split(" "),
  ..."asset_not_granted effect_not_granted all_criteria_pass no_metric_delta no_new_hypothesis deadline_passed".split(" "),
  ..."iterations cost parallel_candidates scope run_effect_uncertain policy_regression,security_regression".split(" "),
  ..."mission_state several_candidates_in_progress candidate_outside_the_grant round_without_comparison champion_evidence job_without_grant_use engineering_output safety_verdict comparison_conflict grant_state"
    .split(" ")
    .map((what) => `state_unreadable:${what}`),
  ..."no_grant mission tenant digest clock not_activated use_settled use_unknown".split(" ").map((why) => `grant_refused:${why}`),
];

describe("the headline of a refusal", () => {
  it.each([
    ["sfx.spec.goal_without_acceptance_truth: stated goal 1 has no acceptance truth", "stated goal 1 has no acceptance truth"],
    ["certification is of the current SANDBOX_TESTED record", 'certification is of the current "Tested in the sandbox" record'],
    ["the sandbox_certification of the blueprint is missing", "the certification in the sandbox of the design is missing"],
    ["a PASS needs a passing evaluation", "a passing result needs a passing evaluation"],
    ["not a valid sfx.mission_command.v1", "not a valid mission command"],
    ["The API refused the token", "The API refused the token"],
    ["A result exists already.", "A result exists already."],
  ])("%s", (written, said) => {
    expect(errorText(written)).toBe(said);
  });
});

describe("an issue of a step", () => {
  it.each([
    ["Open question: [gap:goals] No measurable goal is stated.", "Open question: No measurable goal is stated."],
    ["Open question: [gap:truth:goal-1] Goal goal-1 has no truth.", "Open question: Goal goal-1 has no truth."],
    ["Open question: Which CLIENT data may be used?", "Open question: Which CLIENT data may be used?"],
    ["The record is SANDBOX_TESTED", 'The record is "Tested in the sandbox"'],
  ])("%s", (written, said) => {
    expect(issueText(written)).toBe(said);
  });
});

describe("a known limitation", () => {
  it("is in words when the service wrote it", () => {
    expect(limitationText(`Checks nobody stated a result for: ${CHECK_IDS.join(", ")}.`)).not.toMatch(/HO-|_|SAST/);
    expect(limitationText("Run run-1 did not pass completely: outcome FAILED, 2 of 5 tests not passed.")).toBe(
      'Run run-1 did not pass completely: outcome "Failed", 2 of 5 tests not passed.',
    );
  });

  it.each(["scope", "PASS for NEW_REQUIRED", "Synthetic data only", "Run 3 of the pilot: FAILED"])(
    "%s stays as a person typed it",
    (typed) => {
      expect(limitationText(typed)).toBe(typed);
    },
  );
});

describe("the codes the server writes", () => {
  it.each(WRITTEN)("%s has words", (code) => {
    expect(codeWords(code)).toBeDefined();
    expect(codeWords(code)).not.toContain("_");
  });

  it("never shows an unknown code where only a string fits, and keeps what a person wrote", () => {
    expect(codeText("a_reason_added_later")).toBe(UNKNOWN_CODE);
    expect(codeText("known_and,security_regression")).toBe(UNKNOWN_CODE);
    expect(codeText("Wrong goal")).toBe("Wrong goal");
  });

  it("says the names inside the sentences of the service", () => {
    expect(missingReason("the scenario is not SANDBOX_CERTIFIED")).toBe("the scenario is not certified in the sandbox");
    expect(missingReason("not the plan of the built blueprint")).toBe("not the plan of the built design");
    expect(missingReason("not checked, because the part that names it is missing: engineering_job")).toBe(
      "not checked, because the part that names it is missing: build job",
    );
    expect(serverText("no PASS verdict of this package")).toBe("no passing verdict of this package");
    expect(serverText("gap[missing_capability]: nothing reads the mailbox")).toBe("nothing reads the mailbox");
    expect(serverText("sfx.limitation.sef_contract_not_published")).toBe(
      "The contract of the engineering service is not published",
    );
    expect(partWords("blueprint")).toBe("Design");
  });
});

describe.each(["en", "pl"] as const)("the codes the server writes, in %s", (language) => {
  const said = codesIn(language);

  it.each(WRITTEN)("%s has words", (code) => {
    expect(said.codeWords(code)).toBeDefined();
    expect(said.codeWords(code)).not.toContain("_");
  });

  it("keeps what a person wrote", () => {
    expect(said.codeText("Wrong goal")).toBe("Wrong goal");
    expect(said.limitationText("Synthetic data only")).toBe("Synthetic data only");
    expect(said.codeText("a_reason_added_later")).toBe(said.UNKNOWN_CODE);
  });

  it("says the codes inside an English sentence and keeps a sentence as the service sent it elsewhere", () => {
    const sent = `Checks nobody stated a result for: ${CHECK_IDS.join(", ")}.`;
    if (language === "en") {
      expect(said.limitationText(sent)).not.toMatch(/HO-|_|SAST/);
    } else {
      expect(said.limitationText(sent)).toBe(sent);
    }
  });
});
