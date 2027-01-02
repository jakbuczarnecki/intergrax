// What carries out a rule or a decision, and which test checks it, as the service recorded both.
import type { components } from "../../api/schema.gen";
import { Banner } from "../../components/Banner";
import { ruleTexts } from "../../language/catalog/rules";
import { useLanguage, useTexts } from "../../language/context";
import type { Language } from "../../language/language";
import { perLanguage } from "../../language/perLanguage";
import { designWordsIn } from "./designWords";
import { useWords, wordsIn } from "./words";

type Schemas = components["schemas"];
export type RuleCheck = Schemas["RuleCheck"];

function ruleWordsOf(language: Language) {
  const texts = ruleTexts[language];
  const nouns: Record<RuleCheck["kind"], string> = texts.noun;
  const { REUSE } = designWordsIn(language);
  const { words } = wordsIn(language);
  return {
    /** What a test case is expected to show, as its author stated it (UXF-RT-09). */
    handlingWords: (value: Schemas["TestCase"]["expected_handling"]): string =>
      value ? texts.handling[value] : texts.notStated,
    /** In words, what carries out one rule or decision. */
    bindingWords(rule: RuleCheck): string {
      if (rule.binding_status === "NOT_RECORDED_BY_DESIGN") {
        return texts.designSilent;
      }
      if (rule.binding_status === "NOT_BOUND_YET") {
        return texts.nothingYet(nouns[rule.kind]);
      }
      const part = rule.capability_id ?? texts.partNotRecorded;
      if (rule.binding_status !== "REUSE") {
        return texts.newCode(part);
      }
      return texts.existingPart(part, REUSE[rule.reuse_class ?? ""] ?? texts.useNotRecorded);
    },
    testWords: (rule: RuleCheck): string =>
      rule.test_ids.length === 0 ? texts.noTest : texts.tests(rule.test_ids.join(", ")),
    outcomeWords: (outcome: string) => words(outcome).toLowerCase(),
  };
}

const BY_LANGUAGE = perLanguage(ruleWordsOf);

/** The words of a rule check in the chosen language. */
export const useRuleWords = () => BY_LANGUAGE[useLanguage().language];

// English, the source language, for the screens that are not translated yet.
export const { handlingWords, bindingWords, testWords } = BY_LANGUAGE.en;

function Gap({ rules, says }: { rules: readonly RuleCheck[]; says: (rule: RuleCheck) => string }) {
  return (
    <ul>
      {rules.map((rule) => (
        <li key={`${rule.kind} ${rule.requirement_id}`} className="user-text">
          <strong>{rule.text}</strong> - {says(rule)}
        </li>
      ))}
    </ul>
  );
}

/**
 * Every statement that nothing carries out or no test checks, in words (UXF-RT-01, UXF-RT-22).
 * What holds for all of them alike is said once.
 */
export function RuleGaps({
  checks,
  hasDesign,
  hasPlan,
}: {
  checks: readonly RuleCheck[];
  hasDesign: boolean;
  hasPlan: boolean;
}) {
  const t = useTexts(ruleTexts);
  const { bindingWords, testWords } = useRuleWords();
  if (checks.length === 0) {
    return <p>{t.noStatement}</p>;
  }
  // Statements the contracts cannot link are listed once, neither as failed nor as covered.
  const unrecorded = checks.filter((rule) => rule.binding_status === "NOT_RECORDED_BY_DESIGN");
  const linkable = checks.filter((rule) => rule.binding_status !== "NOT_RECORDED_BY_DESIGN");
  const unbound = linkable.filter((rule) => rule.binding_status === "NOT_BOUND_YET");
  const untested = linkable.filter((rule) => rule.test_ids.length === 0);
  const allUntested = untested.length === linkable.length;
  return (
    <section aria-label={t.gapsRegion} className="statement-group">
      {unrecorded.length === 0 ? null : (
        <Banner tone="warning">
          <p>{t.notRecorded}:</p>
          <ul>
            {unrecorded.map((rule) => (
              <li key={`${rule.kind} ${rule.requirement_id}`} className="user-text">
                <strong>{rule.text}</strong>
              </li>
            ))}
          </ul>
        </Banner>
      )}
      {unbound.length === 0 ? (
        <p>{t.allBound}</p>
      ) : !hasDesign ? (
        <>
          <p>{t.noDesign}</p>
          <Gap rules={unbound} says={bindingWords} />
        </>
      ) : (
        <Banner tone="danger">
          <p>{t.noEffect}</p>
          <Gap rules={unbound} says={bindingWords} />
        </Banner>
      )}
      {untested.length === 0 ? (
        <p>{t.allTested}</p>
      ) : !hasPlan && allUntested ? (
        <Banner tone="warning">{t.testsLater}</Banner>
      ) : (
        <Banner tone="warning">
          <p>{t.unchecked}</p>
          <Gap rules={untested} says={testWords} />
        </Banner>
      )}
    </section>
  );
}

/** Known failures travel with a new version, so nobody inherits one unawares (UXF-RT-06). */
export function PreviousRun({ run }: { run: Schemas["PreviousRunFailures"] | null }) {
  const t = useTexts(ruleTexts);
  const { when, designVersion } = useWords();
  const { outcomeWords } = useRuleWords();
  if (!run) {
    return <p>{t.noEarlierRun}</p>;
  }
  const at = when(run.finished_at);
  const design = designVersion(run.blueprint_version);
  return run.cases.length === 0 ? (
    <p>{t.noFailedCase(at, design)}</p>
  ) : (
    <Banner tone="warning">
      <p>{t.failedCases(at, design)}</p>
      <ul>
        {run.cases.map((item) => (
          <li key={item.test_id}>
            {t.case} <code>{item.test_id}</code>: {outcomeWords(item.outcome)}
          </li>
        ))}
      </ul>
    </Banner>
  );
}
