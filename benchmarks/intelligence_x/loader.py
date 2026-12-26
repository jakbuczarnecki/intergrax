# © Artur Czarnecki. All rights reserved.

"""Bounded loading of task files. Each file holds a JSON list of tasks."""

from __future__ import annotations

from pathlib import Path

from benchmarks.intelligence_x.schema import TaskSpec
from benchmarks.intelligence_x.vocabulary import Population
from pydantic import TypeAdapter

SUITE_ROOT = Path(__file__).resolve().parent
MAX_TASK_FILE_BYTES = 512_000
MAX_TASK_FILES = 100
_TASKS = TypeAdapter(list[TaskSpec])


def load_task_directory(directory: Path) -> tuple[TaskSpec, ...]:
    files = sorted(directory.glob("*.json"))
    if len(files) > MAX_TASK_FILES:
        raise ValueError("too many task files")
    tasks: list[TaskSpec] = []
    for path in files:
        if path.stat().st_size > MAX_TASK_FILE_BYTES:
            raise ValueError(f"task file too large: {path.name}")
        tasks.extend(_TASKS.validate_json(path.read_bytes()))
    ids = [t.task_id for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate task_id in population")
    return tuple(sorted(tasks, key=lambda t: t.task_id))


def load_open_population(population: Population) -> tuple[TaskSpec, ...]:
    return load_task_directory(SUITE_ROOT / "populations" / population.value)
