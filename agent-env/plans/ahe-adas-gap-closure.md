# AHE ADAS gap closure (T-IGX-305-A)

Mandate: governance/mandates/M-004.yaml

Closes the controller residuals of T-IGX-294-A. Lab only, no paid calls, no activation.

- Durable accounting: reserve the per-arm upper bound before dispatch, settle after; refusal or
  settlement failure never ends in success.
- Durable trial history and economic reports (SQLite).
- Per-scenario cost, latency and tokens from the execution port into the eval runs.
- Selection policy and decision digest sealed in the evidence bundle; old digests unchanged.
- Experience publication through its authority after sealing; denial is a normal result.

- [x] Implement and test
- [x] Ticket, gate, push, PR (PR 1125)
- [!] Review and fix findings - waiting: reviewer local_7b63f63b
