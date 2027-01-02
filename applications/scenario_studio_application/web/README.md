# Scenario Studio web

## How to add a text

1. Add the key in English to the catalog of the screen group in `src/language/catalog/`, then in Polish (a missing key is a type error).
2. A text with a value or a count is a function; count with `counted` and write moments with `formatMoment` (`src/language/format.ts`).
3. In the screen, read it with `const t = useTexts(homeTexts)`; a base component receives its text from the caller.
4. Use the terms of `src/language/TERMS.md`; what a person wrote, codes, identifiers and service texts are shown as they are.
5. Remove a translated screen folder from `NOT_YET_TRANSLATED` in `src/language/language.test.tsx`; all else is checked for text outside the catalog.
