# Approve, build and run

No persona acts here. The Studio enforces who may do what; a refusal is final.

| What | Tool | Who |
|---|---|---|
| Approve the blueprint digest, with a reason | `sfx_approve_blueprint` | the human, in the Studio |
| Or reject it, with a reason | `sfx_reject_blueprint` | the human, in the Studio |
| Prepare the delegated engineering draft | `sfx_prepare_engineering_draft` | agent, on request |
| Hand off to engineering | `sfx_submit_engineering`, `sfx_submit_agentic_handoff` | the human, in the Studio |
| Run the engineering job | `sfx_run_job` | only when the user asks |
| Read the job | `sfx_show_job` | agent |
| Safety gates | `sfx_check_safety` | only when the user asks |
| Sandbox run (L2) | `sfx_run_sandbox` | only when the user asks |
| Evaluate the run | `sfx_evaluate_run` | only when the user asks |
| Read the verdict | `sfx_show_verdict` | agent |

Before an approval, show the user the blueprint and its digest (`sfx_show`). Report job states and verdicts
exactly as returned. An evaluation is not a certification and nothing here admits a scenario to production.
