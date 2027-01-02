# OD-SFX-25 - Microsoft Defender as the malware scanner of Scenario Studio

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-25 |
| **Stage** | SCENARIO-FACTORY-X |
| **Status** | **RECORDED - OPERATOR INSTRUCTION (NOT SIGNED)**; applies to the isolated SFX integration branch and reaches `development` only with the publication of the SFX product |
| **Provenance** | Chat message of the Operator of 2026-12-29, recorded by an agent session as an English rendering: "Consent to the use of Microsoft Defender in Studio". No agent wrote an `Approved:` line. |
| **Tasks** | SFS-W1-04, SFS-W2-09 |

## Facts

- The scenario factory declares a malware scanner port and quarantines every upload without a scanner. The platform has no file malware scanner contract.
- Microsoft Defender is part of Windows; it adds no dependency and no account.

## Decision (English rendering of the operator's instruction)

The Studio host may use the Microsoft Defender of its machine to scan uploaded sources.

## How it is applied

- Explicit setting `SCENARIO_STUDIO_MALWARE_SCANNER=microsoft-defender`; there is no default.
- Only an explicit clean answer about unchanged bytes releases a source. A threat, an error, a timeout or an unclear answer quarantines it.
- The scan runs without remediation, and the host changes no Defender setting.

## What this does not do

- Changes nothing in `intergrax/` and allows no other scanner or vendor.
- Does not lift [OD-SFX-19](OD-SFX-19.md): synthetic documents only. The machine's own Defender settings may send a suspicious file to Microsoft.
- Records no gate as met and grants no production use.
