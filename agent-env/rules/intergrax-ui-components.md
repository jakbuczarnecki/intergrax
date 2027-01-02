---
description: User interface construction rules - every application UI is composed from shared, typed components in layers (tokens, base components, domain parts, screens); load before adding or changing a screen, form or component
loading: auto
---

# Intergrax - user interface components

UI and UX components are components like any other in Intergrax: modular, abstract, with one owner and a typed contract. A screen is **composed** from them, never written out by hand. The rule covers the UI of every application in `applications/`.

## Layers

| Layer | Holds | May use |
|-------|-------|---------|
| 1. Design tokens | colours, spacing, type, breakpoints | nothing |
| 2. Base components | button, field, select, text area, table, dialog, disclosure, description list, status chip, loading / empty / error states | tokens |
| 3. Shared domain parts | parts of the domain that more than one screen shows (a record reference, an action with its result, an evidence chip) and the shared hooks | 1, 2 |
| 4. Screens | the composition of one view: which data, which parts, which action | 1, 2, 3 |

A layer never imports a higher one. A screen never imports another screen.

## Rules

1. **Reuse first.** Before writing a component, look for an existing one. One concept has one component; extend it instead of copying it.
2. **Second use moves it.** Markup, a hook or a word list needed by a second screen moves to layer 2 or 3 in the same change.
3. **No raw controls in screens.** `<button>`, `<input>`, `<select>`, `<textarea>`, `<label>`, `<table>`, `<dialog>`, `<details>`, `<dl>` and inline `style` belong to layer 2.
4. **Typed contract.** Props are typed and minimal. A base component knows no operation, no API type and no route; it fetches nothing and decides nothing about the business.
5. **Logic outside the markup.** Data access and state transitions live in hooks or plain functions, testable without rendering. Rules of the business stay in the service, not in the UI.
6. **Small screens.** A screen file that holds several sections is split into one file per section. A file above about 300 lines needs a reason in the review.
7. **States and accessibility are part of the component.** Label, error text, focus, keyboard use, loading, empty and refused states are solved once, in the component.
8. **Texts.** User-visible texts stay apart from logic, so that they can move to a language catalogue without changing the component.
9. **Tests.** A base component and a shared part have their own test. A screen test covers the composition, not the component again.

## Check before review

- No raw control of rule 3 in the changed screens; a lint rule in the application enforces it where the toolchain allows.
- No second component, hook or word list for a concept that already has one.
- Refactoring to this rule changes no behaviour: the existing tests stay green without weakened assertions.

Existing code that does not comply is repaired when it is touched, or by a task of its own; new code complies from the start.
