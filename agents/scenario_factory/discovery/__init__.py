# © Artur Czarnecki. All rights reserved.

"""Goal-first discovery: CON-01 to an editable CON-02 record (SFS-W1-05).

The runnable agent lives in ``.agent`` (imported explicitly, it pulls in the runtime).
"""

from agents.scenario_factory.persistence import SfxScope

from .completeness import answered_groups, completeness_bp
from .errors import DiscoveryError, ScopeMismatchError
from .evaluation import (
    DiscoveryCompletenessPolicy,
    DiscoveryEvaluationCase,
    DiscoveryEvaluationReport,
    run_discovery_evaluation,
)
from .interview import (
    Assumption,
    Question,
    confirm_assumption,
    edit_record,
    next_question,
    start_discovery,
    submit_answer,
)
from .ports import DiscoveryRecords

__all__ = [
    "Assumption",
    "DiscoveryCompletenessPolicy",
    "DiscoveryError",
    "DiscoveryEvaluationCase",
    "DiscoveryEvaluationReport",
    "DiscoveryRecords",
    "Question",
    "SfxScope",
    "ScopeMismatchError",
    "answered_groups",
    "completeness_bp",
    "confirm_assumption",
    "edit_record",
    "next_question",
    "run_discovery_evaluation",
    "start_discovery",
    "submit_answer",
]
