// The texts of the links between scenarios, declared on the Design screen before a version is published.
import { defineCatalog } from "../../catalog";

export const linkTexts = defineCatalog(
  {
    title: "Links with other scenarios",
    what: "the links with other scenarios",
    question: "This customer has other scenarios. Does this one use anything of them?",
    declared: (version: number) => `The links of summary version ${version} are declared.`,
    needed: (version: number) =>
      `A person declares the links of summary version ${version}, or states that there are none, before a design is published.`,
    noSummary: "The scenario has no stored summary yet, so no link can be declared.",
    ownOutputs: "What this scenario offers to the others",
    noOwnOutputs: "This scenario offers no output.",
    offer: (output: string, kind: string, meaning: string) => `${output} (${kind}): ${meaning}`,
    noOffers: (scenario: string) => `${scenario} offers no output.`,
    use: (scenario: string, output: string) => `Use of ${output} of ${scenario}`,
    meaning: (kind: string, meaning: string) => `${kind}: ${meaning}`,
    notUsed: "Not used",
    used: "Used",
    feeds: (input: string) => `Used as input: ${input}`,
    dependents: "Scenarios whose links this change breaks, and you accept it (names separated by commas)",
    confirm: (version: number) => `Declare these links for summary version ${version}`,
    none: (version: number) => `State that there are no links for summary version ${version}`,
    done: (version: number) => `The links of summary version ${version} were declared.`,
    publishNeedsLinks: "Declare the links with the other scenarios first.",
  },
  {
    title: "Powiązania z innymi scenariuszami",
    what: "powiązania z innymi scenariuszami",
    question: "Ten klient ma inne scenariusze. Czy ten korzysta z któregoś z nich?",
    declared: (version: number) => `Powiązania wersji ${version} podsumowania są zadeklarowane.`,
    needed: (version: number) =>
      `Zanim projekt zostanie opublikowany, człowiek deklaruje powiązania wersji ${version} podsumowania albo stwierdza, że ich nie ma.`,
    noSummary: "Scenariusz nie ma jeszcze zapisanego podsumowania, więc nie można zadeklarować powiązań.",
    ownOutputs: "Co ten scenariusz oferuje innym",
    noOwnOutputs: "Ten scenariusz nie oferuje żadnego wyniku.",
    offer: (output: string, kind: string, meaning: string) => `${output} (${kind}): ${meaning}`,
    noOffers: (scenario: string) => `${scenario} nie oferuje żadnego wyniku.`,
    use: (scenario: string, output: string) => `Użycie ${output} ze scenariusza ${scenario}`,
    meaning: (kind: string, meaning: string) => `${kind}: ${meaning}`,
    notUsed: "Nieużywane",
    used: "Używane",
    feeds: (input: string) => `Używane jako dane wejściowe: ${input}`,
    dependents:
      "Scenariusze, których powiązania ta zmiana zrywa, a Ty to akceptujesz (nazwy oddzielone przecinkami)",
    confirm: (version: number) => `Zadeklaruj te powiązania dla wersji ${version} podsumowania`,
    none: (version: number) => `Stwierdź, że dla wersji ${version} podsumowania nie ma powiązań`,
    done: (version: number) => `Powiązania wersji ${version} podsumowania zostały zadeklarowane.`,
    publishNeedsLinks: "Najpierw zadeklaruj powiązania z innymi scenariuszami.",
  },
);
