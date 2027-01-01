# AFS-W7-21: counters record at M3 af686cd4 (AFS-W7-22-P455)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-21, :1317-1325).

## Nature

- Recorder's coordination record. It rules on nothing, promotes no row, records no ENTRY and closes no stage.
- M3 = `af686cd497310f2133eae49caac86428a2a77546`. The script was run at the branch head `21863c22e88671f75c9654b23db61e17f153de3e` (development `171a095e1f` plus the OD-AF-114 documentation commit of the same pull request).
- Paths: `AFP` = `docs/project/maintainers/qualification/arch_freeze_program`; `OD-82`, `OD-109`, `OD-112`, `OD-113` = the records of those decisions in `AFP/operator_decisions/`.

## Script run

`uv run python -m scripts.governance.arch_freeze_counters --expect entry`

Exit code: **1**. Output, unchanged:

```json
{
  "exclusion_sets": {
    "W8": {
      "FRZ-FRZ-01": "OPEN",
      "FRZ-FRZ-02": "OPEN",
      "FRZ-FRZ-09": "OPEN",
      "FRZ-FRZ-10": "OPEN",
      "FRZ-FRZ-13": "OPEN"
    },
    "X-1": {
      "FRZ-PRD-01": "OPEN",
      "FRZ-PRD-02": "OPEN",
      "FRZ-PRD-03": "OPEN",
      "FRZ-PRD-04": "OPEN",
      "FRZ-PRD-08": "OPEN",
      "FRZ-PRD-11": "OPEN",
      "FRZ-PRD-12": "OPEN",
      "FRZ-REG-08": "OPEN",
      "FRZ-REL-03": "OPEN",
      "FRZ-REL-05": "OPEN",
      "FRZ-REL-08": "OPEN",
      "FRZ-REL-09": "OPEN",
      "FRZ-REL-10": "OPEN",
      "FRZ-REL-11": "OPEN",
      "FRZ-SEC-01": "OPEN",
      "FRZ-SEC-04": "OPEN",
      "FRZ-SEC-09": "OPEN"
    },
    "X-3": {
      "FRZ-PLG-02": "N/A \u2014 WITH EVIDENCE"
    }
  },
  "expect": "entry",
  "family_count": 26,
  "family_status_counts": {
    "AUD": {
      "PASS": 10
    },
    "BND": {
      "PASS": 6
    },
    "CFG": {
      "PASS": 8
    },
    "CMP": {
      "PASS": 8
    },
    "CTL": {
      "PASS": 12
    },
    "CTR": {
      "PASS": 6
    },
    "DEBT": {
      "OPEN": 1,
      "PASS": 5
    },
    "DOC": {
      "OPEN": 1,
      "PASS": 5
    },
    "EVOL": {
      "PASS": 10
    },
    "EXE": {
      "PASS": 7
    },
    "FRZ": {
      "OPEN": 5,
      "PASS": 8
    },
    "GOV": {
      "PASS": 10
    },
    "HRN": {
      "PASS": 8
    },
    "OBS": {
      "PASS": 7
    },
    "OWN": {
      "PASS": 5
    },
    "PLG": {
      "N/A \u2014 WITH EVIDENCE": 1,
      "PASS": 7
    },
    "PRD": {
      "OPEN": 7,
      "PASS": 5
    },
    "REC": {
      "PASS": 10
    },
    "REG": {
      "OPEN": 1,
      "PASS": 9
    },
    "REL": {
      "OPEN": 6,
      "PASS": 5
    },
    "RPL": {
      "PASS": 4
    },
    "SEC": {
      "OPEN": 3,
      "PASS": 7
    },
    "STA": {
      "PASS": 8
    },
    "TEN": {
      "PASS": 12
    },
    "TRC": {
      "PASS": 12
    },
    "TYP": {
      "PASS": 6
    }
  },
  "malformed": [],
  "outside_allowed": {
    "closed": {
      "blocked": [],
      "open": [
        "FRZ-DEBT-02",
        "FRZ-DOC-06",
        "FRZ-FRZ-01",
        "FRZ-FRZ-02",
        "FRZ-FRZ-09",
        "FRZ-FRZ-10",
        "FRZ-FRZ-13"
      ]
    },
    "entry": {
      "blocked": [],
      "open": [
        "FRZ-DEBT-02",
        "FRZ-DOC-06"
      ]
    }
  },
  "status_counts": {
    "BLOCKED": 0,
    "N/A \u2014 WITH EVIDENCE": 1,
    "OPEN": 24,
    "PASS": 200
  },
  "total_rows": 225,
  "violations": [
    "FRZ-DEBT-02 is OPEN outside the sets allowed at entry",
    "FRZ-DOC-06 is OPEN outside the sets allowed at entry"
  ]
}
```

## Against the AFS-W7-21 acceptance text (specification :1323)

| Clause | Script result | Reading |
| --- | --- | --- |
| 225 rows / 26 families | `total_rows` 225, `family_count` 26, `malformed` empty | met |
| Architecture-scoped `BLOCKED` = 0 | `BLOCKED` 0 | met |
| Architecture-scoped `OPEN` = 0 except the W8 set | 24 `OPEN`: 17 X-1 rows, 5 W8 rows, `FRZ-DEBT-02`, `FRZ-DOC-06` | **not met by the script**; reconciled by decision below |
| Only X-1 rows `OPEN` after W8 | the `closed` list also holds `FRZ-DEBT-02` and `FRZ-DOC-06` beside the five W8 rows | not assessable before W8; the same two rows apply |

## Manual reconciliation

**The script exit is 1. The reconciled result below rests on Operator decisions, not on the script.**

The two violations are `FRZ-DEBT-02 is OPEN outside the sets allowed at entry` and `FRZ-DOC-06 is OPEN outside the sets allowed at entry`. There is no other violation. Decisions on these two rows:

| Source | What it says |
| --- | --- |
| OD-82:61 (point 2) | "The exclusions hold for the current G2; the specification text is corrected after CLOSED". The exclusions are the X-1 exclusions for `FRZ-DOC-06` and `FRZ-DEBT-02`. Bound to G2 `75879377` and M3 candidate `277d417a70`. |
| OD-109:41 (point 8, item 8.1) | "OD-AF-82 point 2: keep DOC-06 and DEBT-02 as X-1 exclusions", bound to `af686cd4`. |
| OD-112:39 (point 7) | "The script may gain FRZ-DEBT-02 and FRZ-DOC-06 in its exclusion list, per the earlier decision (a change on a held path)." |
| OD-112:54 | Points 4 and 7 are changes on held paths and are not made by that change. |

Recorder's reading: none of these lines uses the words "entry quantifier". OD-109 item 8.1 keeps the two rows as X-1 exclusions at `af686cd4`, and X-1 rows are outside the entry expectation; on that basis the two rows are excluded from the entry quantifier.

Why the script does not know them (recorder's check, by reading, no test run):

- `scripts/` is a held prefix (`scripts/governance/held_paths.py`:11) and `AFP/held_path_freeze.v1.json` reads phase `FREEZE_HOLD`, so the change OD-112 point 7 allows was not applied.
- `tests/unit/governance/test_arch_freeze_counters.py`:44-46 asserts that the X-1 list equals the X-1 tags of specification Appendix A, which does not tag these two rows. Adding them to the script alone would fail that test.

Reconciled result: with `FRZ-DEBT-02` and `FRZ-DOC-06` excluded by decision, no row is `OPEN` or `BLOCKED` outside the sets allowed at entry. Both rows stay `OPEN` in the checklist; neither is a PASS.

## I-2 (identity since M3)

`executable_identity_violations(M3, HEAD)` (`tests/qualification/ebh_7/_ebh7_f10_canonical_inputs.py`), run at `171a095e1f`, returns seven paths. They are a declared, explained difference at ENTRY by OD-113 point 1 (OD-113:33); this is not a result of no violation. The pull request of this record changes files under `docs/project/maintainers/qualification/` only. The list is to be read again at the ENTRY head.

- `docs/project/architecture/satellites/INTEGRATIONS_provider_catalog.md`
- `docs/project/architecture/satellites/LLM_ADAPTERS_providers_catalog.md`
- `docs/project/architecture/satellites/PLATFORM_FOUNDATION_extended_depth.md`
- `docs/project/capabilities/plan/SCENARIO_FACTORY.md`
- `docs/project/maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md`
- `docs/project/technical/guides/AGENT_CREATION_GUIDE.md`
- `docs/project/technical/guides/HARNESS_ENVIRONMENT.md`
