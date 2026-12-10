# ECS-S5-19 (WB05) - AUD, COR, DRV, CLS (pending AUD)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-19, WB05). This record is a stub: the producer (DES, EXE, EVD, DIS) does not audit its own work.

| Stage | Task id | State | Note |
|---|---|---|---|
| DES | EQO-W3-WB05-DES | done | `PREREGISTRATION.md`, `PREREGISTRATION.sha256`, commit `40e3ec1fb2ca3f469cc61402a2768ce87b5f4fb7` |
| EXE | EQO-W3-WB05-EXE | done | `EXE_RECORD.md`; run revision `8151506f650e3488a08d9a7ffbac46564ed23b4e` |
| EVD | EQO-W3-WB05-EVD | done | `EVD_MANIFEST.json` |
| DIS | EQO-W3-WB05-DIS | done (producer) | `DIS_RECORD.md` |
| AUD | EQO-W3-WB05-AUD | pending AUD | independent verifier; the verdict must be bound to run revision `8151506f650e3488a08d9a7ffbac46564ed23b4e` |
| COR | EQO-W3-WB05-COR | pending AUD | no confirmed defect in this run; N/A with evidence if AUD confirms the dispositions; if AUD confirms a defect, a correction with a negative test follows |
| DRV | EQO-W3-WB05-DRV | pending AUD | revalidation only if the pin moves after the audit |
| CLS | EQO-W3-WB05-CLS | pending AUD | area closes after AUD |
