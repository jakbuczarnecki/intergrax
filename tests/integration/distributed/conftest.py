# © Artur Czarnecki. All rights reserved.

"""One throwaway native PostgreSQL cluster per W8 test module; unavailable is a failure, not a skip."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from testing_support.native_postgresql_cluster import NativePostgreSQLCluster, native_postgresql_cluster
from tests.integration.distributed._w8_runner import Topology


@pytest.fixture(scope="module")
def postgresql_cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[NativePostgreSQLCluster]:
    with native_postgresql_cluster(tmp_path_factory.mktemp("w8pg")) as cluster:
        yield cluster


@pytest.fixture
def topology(postgresql_cluster: NativePostgreSQLCluster, tmp_path: Path) -> Iterator[Topology]:
    with Topology(postgresql_cluster, tmp_path) as running:
        yield running
