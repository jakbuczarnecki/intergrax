# Env proof of KR-52 to KR-56 at T3 (AFS-W7-05-P274)

## Run

- Run id: 51933730788, attempt 1, conclusion: success
- URL: https://github.com/jakbuczarnecki/intergrax/actions/runs/51933730788
- Workflow: env-proof-kr52-56 (trigger: push), 2026-12-26T10:19:16Z to 10:30:49Z
- Head SHA: 305ee0cd375062285b87b76da9e9d53311967018 (branch af-env-proof-kr52-56-t3, never merged)
- Candidate T3: ef79ae447d20f71099aea0a045c25c93f777cbe8
- `git diff --name-only T3 HEAD`: `.github/workflows/env-proof-kr52-56.yml` only
- Workflow file: taken from origin/af-env-proof-kr52-56 (34ddb4c576). Only change: the push branch filter and the header comment naming it, now af-env-proof-kr52-56-t3. No secrets.

## Results (from the JUnit XML files and the run's summary step)

| Row | Expected | Passed | Failed | Error | Skipped | Not executed |
| --- | --- | --- | --- | --- | --- | --- |
| KR-52 (Qdrant) | 5 | 5 | 0 | 0 | 0 | 0 |
| KR-53 (Kafka, RabbitMQ) | 4 | 4 | 0 | 0 | 0 | 0 |
| KR-54 (Redis) | 8 | 8 | 0 | 0 | 0 | 0 |
| KR-55 (PostgreSQL) | 1 | 1 | 0 | 0 | 0 | 0 |
| KR-56 (Ollama embeddings) | 4 | 4 | 0 | 0 | 0 | 0 |

Total: 22 of 22 passed. All six services reported READY and reachable.

KR-56 ran after a second locked sync without the `dev` extra (workflow design, unchanged from the earlier proof branch). It ran as two pytest calls: e2e and embedding (2 passed, 502 s), rerankers (2 passed, 8 s).

## Services (image, pulled digest)

| Service | Image | Digest (sha256) |
| --- | --- | --- |
| Qdrant | qdrant/qdrant:v1.16.2 | dab6de32f7b2cc599985a7c764db3e8b062f70508fb85ca074aa856f829bf335 |
| Redis | redis:7.2.4 | 5a93f6b2e391b78e8bd3f9e7e1e1e06aeb5295043b4703fb88392835cec924a0 |
| Kafka | apache/kafka:3.7.0 | 41c20d65b0a2180b9deca056d47540771752e69fe9225d5748dd65a25a9675d7 |
| RabbitMQ | rabbitmq:3.13-management | e582c0bc7766f3342496d8485efb5a1df782b5ce3886ad017e2eaae442311f69 |
| PostgreSQL | postgres:16.6 | 557fea37a744d5f4c8faab304b0a90858b53ab119735a88c131fd19dab802f36 |
| Ollama | ollama/ollama:0.12.3 | c622a7adec67cf5bd7fe1802b7e26aa583a955a54e91d132889301f50c3e0bd0 |

Embedding model: nomic-embed-text:latest (id 0a109f422b47, 274 MB). Runner: ubuntu-24.04, CPython 3.12.3.

## Raw files

`.tmp/proof/env/t3/artifact/` (untracked, local) holds the per-row logs, JUnit XML and service logs (GitHub keeps the artifact 30 days).
