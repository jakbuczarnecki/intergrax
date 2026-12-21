# `platform.secrets_flags`

**Bundle:** `platform` · **Version:** 1.0.0 · **Risk:** `high`

## Purpose

Secret presence checks and feature-flag evaluation.

## How it works

platform.get_secret (presence check, never the value) + evaluate_feature_flag bindings.

## How to use

Restrict to HIGH risk agents on trusted hosts.

## What you get

Governed secret presence and flags without secret values or env leakage in agents.

## Tools unlocked

| `tool_id` | Role |
|-----------|------|
| `platform.get_secret` | Check secret presence by key (value is never returned) |
| `platform.evaluate_feature_flag` | Evaluate feature flag |

## Related skills

- `platform.concierge`
- `ops.security_audit`
