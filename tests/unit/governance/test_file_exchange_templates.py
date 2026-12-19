# © Artur Czarnecki. All rights reserved.
"""The File Exchange 1.5 templates must satisfy the shared validator once placeholders are filled."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from scripts.governance import file_exchange_contract as fxc

COORDINATION = Path(__file__).resolve().parents[3] / "coordination"
SHA_A, SHA_B, SHA_C = "a" * 40, "b" * 40, "c" * 40


def read(name: str) -> str:
    return (COORDINATION / name).read_text(encoding="utf-8")


def fill(text: str, **named: str) -> str:
    """Replace the named placeholders, then every remaining <placeholder> with concrete text."""
    for key, value in named.items():
        text = text.replace(f"<{key}>", value)
    return re.sub(r"<(?!!--)[^<>\n]+>", "filled-value", text)


MODES = "REPORT_ONLY|DIRECT_DEVELOPMENT|AUTHORIZED_INTEGRATION"


def spec_for(mode: str) -> str:
    text = fill(
        read("SPEC_TEMPLATE.md"),
        **{"BASELINE_SHA": SHA_A, "TREE_SHA": SHA_B, MODES: mode},
    )
    if mode == "REPORT_ONLY":  # A report-only SPEC has no product write paths.
        text = text.replace("- Product write paths: filled-value; filled-value", "- Product write paths: NONE")
        text = text.replace("- New files: filled-value", "- New files: NONE")
    return text


@pytest.fixture(scope="module")
def spec_text() -> str:
    return spec_for("REPORT_ONLY")


@pytest.mark.parametrize("mode", sorted(fxc.PUBLICATION_MODES))
def test_spec_template_is_valid_in_every_publication_mode(mode):
    fxc.validate_spec(None, spec_for(mode), fxc.CURRENT_VERSION)


def report_text(status: str = "COMPLETE") -> str:
    return fill(
        read("REPORT_TEMPLATE.md"),
        **{
            "COMPLETE|PARTIAL|BLOCKED|FAILED": status,
            "SPEC_COMMIT": SHA_A,
            "CANDIDATE": SHA_C,
            "TREE": SHA_B,
            "40 hex": SHA_A,
            "executor identity": "executor-1",
            "verifier identity": "verifier-1",
        },
    )


def test_spec_template_is_valid_under_1_5(spec_text):
    fxc.validate_spec(None, spec_text, fxc.CURRENT_VERSION)
    assert fxc.template_version(spec_text) == fxc.CURRENT_VERSION
    assert fxc.expected_exits(spec_text) == {"R01": 0, "R02": 1, "CP01": None}
    assert fxc.parse_gates(fxc.field(spec_text, "Mandatory gates")) == {
        "ticket-governance": "pre",
        "report-publication-governance": "post",
    }


def test_spec_template_names_acceptance_record_field():
    assert re.search(r"^- Acceptance record:", read("SPEC_TEMPLATE.md"), re.M)


def test_report_template_is_valid_for_complete_with_pending_post_gate(spec_text):
    text = report_text()
    receipt = fxc.validate_report(spec_text, text, fxc.CURRENT_VERSION)
    assert receipt is not None
    assert receipt["gates"]["report-publication-governance"]["status"] == "PENDING"
    assert fxc.report_status(text) == "COMPLETE"


@pytest.mark.parametrize("status", ["PARTIAL", "BLOCKED", "FAILED"])
def test_report_template_is_valid_for_other_statuses(spec_text, status):
    assert fxc.validate_report(spec_text, report_text(status), fxc.CURRENT_VERSION) is not None


def test_report_template_states_acceptance_rule_and_progress_levels():
    text = read("REPORT_TEMPLATE.md")
    assert (
        "Executor COMPLETE is not task ACCEPTED; acceptance is recorded by the Coordinator "
        "after CI on the exact candidate SHA." in text
    )
    block = text[text.index("## 4. ROADMAP PROGRESS") :]
    for level in ("- Task:", "- Package/capability:", "- Roadmap:"):
        assert level in block


@pytest.mark.parametrize(
    "old, new, message",
    [
        ('"executor_session": "executor-1"', '"executor_session": "verifier-1"', "non-distinct"),
        ('"session_id": "verifier-1",', "", "non-distinct"),
    ],
)
def test_report_template_verifier_must_be_distinct(spec_text, old, new, message):
    text = report_text().replace(old, new)
    with pytest.raises(ValueError, match=message):
        fxc.validate_report(spec_text, text, fxc.CURRENT_VERSION)


def test_report_template_complete_requires_verifier(spec_text):
    text = report_text()
    cut = text.index(',\n  "verifier"')
    text = text[:cut] + "\n}\n```" + text[text.index("```", cut) + 3 :]
    with pytest.raises(ValueError, match="verifier"):
        fxc.validate_report(spec_text, text, fxc.CURRENT_VERSION)


def test_report_template_rejects_exit_125_witness(spec_text):
    text = report_text().replace('"exit_code": 0, "observed"', '"exit_code": 125, "observed"', 1)
    with pytest.raises(ValueError, match="125"):
        fxc.validate_report(spec_text, text, fxc.CURRENT_VERSION)


def test_readme_names_all_publication_modes():
    readme = read("README.md")
    assert fxc.PUBLICATION_MODES == {"REPORT_ONLY", "DIRECT_DEVELOPMENT", "AUTHORIZED_INTEGRATION"}
    for mode in fxc.PUBLICATION_MODES:
        assert f"`{mode}`" in readme


def test_coordinator_instructions_reference_acceptance_script():
    assert "scripts/governance/file_exchange_accept.py" in read("ARCHITECT_COORDINATOR_INSTRUCTIONS.md")
    assert "scripts/governance/file_exchange_accept.py" in read("README.md")
