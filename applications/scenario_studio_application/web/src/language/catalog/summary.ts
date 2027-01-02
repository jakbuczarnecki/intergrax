// The parts of a scenario summary: one name each, for every screen that shows, edits, previews or approves it.
import { defineCatalog } from "../catalog";

export const summaryTexts = defineCatalog(
  {
    part: {
      title: "Title",
      objective: "Goal",
      actors: "Who takes part",
      inputs: "What comes in",
      outputs: "What comes out",
      business_rules: "Rules",
      decision_points: "Decisions",
      integrations_required: "Connected systems",
      non_functional: "Volume and speed",
      acceptance_criteria: "How success is measured",
      authority_level_requested: "Level of action requested",
    },
    /** The two targets of volume and speed, named alike where they are read and where they are changed. */
    target: {
      volume_per_day: "Cases per day",
      latency_p95_target_ms: "Time target for one case (milliseconds, 95th percentile)",
    },
    successCheck: "Success check",
    /** One entry of a part, by the prefix the service puts before its ID. */
    entry: {
      actor: "Participant",
      input: "Input",
      output: "Output",
      integration: "Connected system",
      criterion: "Success check",
      rule: "Rule",
      decision: "Decision",
    },
    answerWithin: (milliseconds: string) => `Answer within ${milliseconds} ms`,
    handlePerDay: (cases: string) => `Handle ${cases} cases per day`,
  },
  {
    part: {
      title: "Tytuł",
      objective: "Cel",
      actors: "Kto bierze udział",
      inputs: "Co wchodzi",
      outputs: "Co wychodzi",
      business_rules: "Reguły",
      decision_points: "Decyzje",
      integrations_required: "Połączone systemy",
      non_functional: "Liczba spraw i szybkość",
      acceptance_criteria: "Jak mierzyć sukces",
      authority_level_requested: "Wnioskowany poziom działania",
    },
    target: {
      volume_per_day: "Sprawy na dzień",
      latency_p95_target_ms: "Docelowy czas jednej sprawy (milisekundy, 95. percentyl)",
    },
    successCheck: "Kryterium sukcesu",
    entry: {
      actor: "Uczestnik",
      input: "Dane wejściowe",
      output: "Wynik",
      integration: "Połączony system",
      criterion: "Kryterium sukcesu",
      rule: "Reguła",
      decision: "Decyzja",
    },
    answerWithin: (milliseconds: string) => `Odpowiedź w czasie do ${milliseconds} ms`,
    handlePerDay: (cases: string) => `Sprawy do obsłużenia dziennie: ${cases}`,
  },
);
