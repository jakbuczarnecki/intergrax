# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP21 production delta dispositions: the product repairs merged after RP20.

ECS-S5-42 FIXR and FIXS, and the certification Dockerfile repair of this re-pin. One path-exact row per path,
head = af2952782b (``4aa203fd8b`` of ``ec-integration`` plus that repair). Each
description was written from the diff. The witness is a test file that exists and covers the change (for a Dockerfile
or a dependency list, the tests of the declaration). Which of them were run is recorded in ``REPIN_21.md``; a row is
not a ``witness=PASS`` claim. Produced by the implementer; not an independent verification.
"""

from __future__ import annotations

from typing import Final

# The certification Dockerfile repair on top of the merge of ECS-S5-42-FIXS into ec-integration.
ECS_S2_01_RP21_QUALIFICATION_HEAD: Final[str] = "af2952782b308222b5a9986695c5335666c2b981"

ECS_S2_01_RP21_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "applications/attestation_demo/docker/Dockerfile",
        (
            "f6ab7100b2: the runtime stage installs libgl1 and libglib2.0-0, needed by the opencv package that local "
            "docling parsing loads. No image was built."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/attestation_demo/pyproject.toml",
        (
            "7ce2f8f84c: the application dependency on Intergrax-ai adds the parsing-docling extra, because its "
            "profile binds providers whose client package no runtime extra carried."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/dispute_sim_application/docker/Dockerfile",
        (
            "f6ab7100b2: the runtime stage installs libgl1 and libglib2.0-0, needed by the opencv package that local "
            "docling parsing loads. No image was built."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/dispute_sim_application/pyproject.toml",
        (
            "7ce2f8f84c: the application dependency on Intergrax-ai adds the parsing-docling extra, because its "
            "profile binds providers whose client package no runtime extra carried."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/intergrax_assistant_application/docker/Dockerfile",
        (
            "f6ab7100b2: the runtime stage installs libgl1 and libglib2.0-0, needed by the opencv package that local "
            "docling parsing loads. No image was built."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/intergrax_assistant_application/pyproject.toml",
        (
            "7ce2f8f84c: the application dependency on Intergrax-ai adds the parsing-docling extra, because its "
            "profile binds providers whose client package no runtime extra carried."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/lab_application/docker/Dockerfile",
        (
            "f6ab7100b2: the runtime stage installs libgl1 and libglib2.0-0, needed by the opencv package that local "
            "docling parsing loads. No image was built."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/lab_application/pyproject.toml",
        (
            "7ce2f8f84c: the application dependency on Intergrax-ai adds the parsing-docling extra, because its "
            "profile binds providers whose client package no runtime extra carried."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/legal_application/docker/Dockerfile",
        (
            "f6ab7100b2: the runtime stage installs libgl1 and libglib2.0-0, needed by the opencv package that local "
            "docling parsing loads. No image was built."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/legal_application/pyproject.toml",
        (
            "7ce2f8f84c: the application dependency on Intergrax-ai adds the parsing-docling extra, because its "
            "profile binds providers whose client package no runtime extra carried."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/local_workspace_application/docker/Dockerfile",
        (
            "f6ab7100b2: the runtime stage installs libgl1 and libglib2.0-0, needed by the opencv package that local "
            "docling parsing loads. No image was built."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/local_workspace_application/docker/Dockerfile.linux-certification",
        (
            "f6ab7100b2: the certification image installs libgl1 and libglib2.0-0 with the application dependencies. "
            "af2952782b: it copies and lists as workspace members all six agents the application depends on, not "
            "three. No image was built."
        ),
        "tests/unit/applications/local_workspace_application/test_lkw_linux_container_certification.py",
    ),
    (
        "applications/local_workspace_application/host/background_worker_constructor.py",
        (
            "947b70e615, 3650c5d35c: the constructor protocol takes tenant_coverage, and the Local Workspace coverage "
            "lets a covered tenant other than the host's run only its artifact retention sweep."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py",
    ),
    (
        "applications/local_workspace_application/host/background_worker_factory.py",
        (
            "947b70e615: tenant_coverage is passed to every worker constructor, injected ones included, so a "
            "constructor that cannot take it fails at start."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_background_injected_constructor.py",
    ),
    (
        "applications/local_workspace_application/pyproject.toml",
        (
            "7ce2f8f84c: the application dependency on Intergrax-ai adds the parsing-docling extra, because its "
            "profile binds providers whose client package no runtime extra carried."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py",
        (
            "3650c5d35c: a job of a covered foreign tenant now gets no row or result and a refusal under the host "
            "tenant (it required a FAILED row before); a new test widens the coverage to keep the host execution "
            "barrier checked."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_background_injected_constructor.py",
        (
            "947b70e615: new tests; an injected worker constructor receives the tenant coverage, and one that cannot "
            "take it is refused."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_background_injected_constructor.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_kafka_tenant_isolation.py",
        (
            "3650c5d35c: the proof-tenant case requires no status or result row and two refusal entries under the host "
            "tenant, instead of the FAILED row."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_kafka_tenant_isolation.py",
    ),
    (
        "applications/poc_template_application/docker/Dockerfile",
        (
            "f6ab7100b2: the runtime stage installs libgl1 and libglib2.0-0, needed by the opencv package that local "
            "docling parsing loads. No image was built."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/poc_template_application/pyproject.toml",
        (
            "7ce2f8f84c: the application dependency on Intergrax-ai adds the parsing-docling extra, because its "
            "profile binds providers whose client package no runtime extra carried."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/research_application/docker/Dockerfile",
        (
            "f6ab7100b2: the runtime stage installs libgl1 and libglib2.0-0, needed by the opencv package that local "
            "docling parsing loads. No image was built."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/research_application/pyproject.toml",
        (
            "7ce2f8f84c: the application dependency on Intergrax-ai adds the parsing-docling and integrations-requests "
            "extras, because its profile binds providers whose client package no runtime extra carried."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "intergrax/applications/_shared/queue_worker_wiring.py",
        (
            "947b70e615: the Nexus Celery composition passes artifact_sweep_tenant_ids to the worker registry, not "
            "only to the schedule."
        ),
        "tests/unit/queueing/test_worker_bootstrap_sweep_coverage.py",
    ),
    (
        "intergrax/integrations/providers/message_bus/rabbitmq/bundle.py",
        ("947b70e615: create_rabbitmq_worker takes an optional tenant_coverage. build_rabbitmq_transport passes none."),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_worker.py",
    ),
    (
        "intergrax/integrations/providers/message_bus/rabbitmq/opens.py",
        ("947b70e615: open_rabbitmq_worker takes an optional tenant_coverage and gives it to the worker."),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_worker.py",
    ),
    (
        "intergrax/integrations/providers/relational_store/postgresql/config.py",
        (
            "947b70e615: new optional statement_timeout_seconds (INTERGRAX_POSTGRESQL_STATEMENT_TIMEOUT_SECONDS), off "
            "by default; annotation and layout lint fixes in the same file."
        ),
        "tests/unit/integrations/providers/relational_store/test_postgresql_connection_bounds.py",
    ),
    (
        "intergrax/integrations/providers/relational_store/postgresql/session.py",
        (
            "947b70e615: provider connections get TCP keepalive parameters the DSN does not set (none for a service "
            "DSN) and, when configured, the statement timeout as a startup option. An injected connection_factory gets "
            "neither."
        ),
        "tests/unit/integrations/providers/relational_store/test_postgresql_connection_bounds.py",
    ),
    (
        "intergrax/queueing/providers/kafka/kafka_delivery.py",
        ("947b70e615: KafkaTenantCoverage is now an alias of the shared TenantCoverage."),
        "tests/unit/queueing/test_kafka_worker_tenant_coverage.py",
    ),
    (
        "intergrax/queueing/providers/kafka/kafka_worker.py",
        (
            "947b70e615, 3650c5d35c: admission is decided by tenant and task name, and the refusal entry is written by "
            "the shared helper with a lifetime."
        ),
        "tests/unit/queueing/test_kafka_worker_tenant_coverage.py",
    ),
    (
        "intergrax/queueing/providers/rabbitmq/rabbitmq_message_consumer.py",
        (
            "3650c5d35c: poll honours timeout_seconds, reading an empty queue again every 0.1 s; close() ends the "
            "wait. auto_ack=True is unchanged."
        ),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_reconnect.py",
    ),
    (
        "intergrax/queueing/providers/rabbitmq/rabbitmq_worker.py",
        (
            "947b70e615, 3650c5d35c: transient poll errors are retried with a pause doubling from 1 s to 30 s; with a "
            "tenant coverage a record it does not admit is kept as a refusal under the host tenant and an unusable "
            "message is dropped."
        ),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_worker.py",
    ),
    (
        "intergrax/queueing/providers/tenant_coverage.py",
        (
            "947b70e615, 3650c5d35c: new module; TenantCoverage (host tenant, covered tenants, task names allowed for "
            "other tenants, refusal lifetime of 30 days by default) and the refusal entry writer."
        ),
        "tests/unit/queueing/test_kafka_worker_tenant_coverage.py",
    ),
    (
        "intergrax/runtime/task/worker_bootstrap.py",
        (
            "947b70e615: with artifact_sweep_tenant_ids the registered retention sweep refuses every other tenant; "
            "without them it is unchanged."
        ),
        "tests/unit/queueing/test_worker_bootstrap_sweep_coverage.py",
    ),
    (
        "intergrax/scaffold/application_pyproject.py",
        ("f6ab7100b2: every scaffold profile declares the parsing-docling extra."),
        "tests/unit/scaffold/test_scaffold_deploy_triad.py",
    ),
    (
        "intergrax/scaffold/docker_templates.py",
        ("f6ab7100b2: the generated application Dockerfile installs libgl1 and libglib2.0-0."),
        "tests/unit/scaffold/test_scaffold_deploy_triad.py",
    ),
)
