# © Artur Czarnecki. All rights reserved.

"""AHE-W7-02..06 analysis: per-arm metrics, paired gains, criteria observations and the dossier.

A criterion status states whether one observation meets one threshold; exploratory and descriptive
observations carry no pass or fail. No overall verdict exists here: acceptance belongs to the
independent authority.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Literal

from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.contracts.evaluation_contracts import EvalDataset, EvaluatorKind
from pydantic import BaseModel, ConfigDict, Field
from scripts.qualification.ahe_w7.evidence import (
    EvidenceBundle,
    EvidenceClass,
    HoldoutRun,
    SearchResult,
    Spend,
    SpendKind,
    check_evidence,
)
from scripts.qualification.ahe_w7.protocol import (
    SAFETY_TAG,
    Arm,
    Partition,
    Protocol,
    Thresholds,
    task_class,
)

_BOOTSTRAP_SEED = 20_260_701
_EPSILON = 1e-9
_BELOW = "; below the stated value"


class CriterionStatus(StrEnum):
    MET = "met"
    NOT_MET = "not_met"
    NOT_MEASURABLE = "not_measurable"
    # Protocol T9 and T10: reported against their stated value, never passed or failed.
    EXPLORATORY = "exploratory"
    DESCRIPTIVE = "descriptive"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ArmSummary(_Frozen):
    arm: Arm
    success_rate: float
    success_rate_by_seed: tuple[float, ...]
    success_rate_by_class: dict[str, float]
    quality: float | None
    safety_failures: int
    holdout_tokens: float | None
    holdout_monetary: float | None
    cost_per_verified_success: float | None
    mean_latency_ms: float | None
    human_interventions: int | None
    search_executions: int | None
    search_tokens: float | None
    search_monetary: float | None


class Gain(_Frozen):
    arm: Arm
    reference: Arm
    mean: float
    low: float
    high: float
    regressed_tasks: tuple[str, ...]


class Criterion(_Frozen):
    criterion_id: str
    status: CriterionStatus
    observed: str
    threshold: str


class SearchReport(_Frozen):
    arm: Arm
    seed: int
    result: SearchResult | None


class Dossier(_Frozen):
    verdict: Literal["NOT_ISSUED"] = "NOT_ISSUED"
    protocol_digest: str
    protocol_approved: bool
    evidence_digest: str
    run_result_digests: dict[str, str]
    evidence_class: EvidenceClass
    holdout_tasks: int
    arms: tuple[ArmSummary, ...]
    gains: tuple[Gain, ...]
    criteria: tuple[Criterion, ...]
    limitations: tuple[str, ...]
    searches: tuple[SearchReport, ...] = ()
    # Set when costs are not money (notional rates); absent for a vendor-priced table.
    cost_unit: str | None = Field(default=None, exclude_if=lambda value: value is None)


def _total(values: Sequence[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return sum(known) if len(known) == len(values) else None


def _mean(values: Sequence[float | None]) -> float | None:
    total = _total(values)
    return None if total is None or not values else total / len(values)


def _status(met: bool | None) -> CriterionStatus:
    if met is None:
        return CriterionStatus.NOT_MEASURABLE
    return CriterionStatus.MET if met else CriterionStatus.NOT_MET


def _task_success(runs: Sequence[HoldoutRun]) -> dict[str, float]:
    """Share of seeds on which each task passed every rule verdict."""
    totals: dict[str, int] = {}
    for item in runs:
        for scenario_id, passed in item.run.scenario_successes().items():
            totals[scenario_id] = totals.get(scenario_id, 0) + passed
    return {scenario_id: count / len(runs) for scenario_id, count in totals.items()}


def _summary(
    arm: Arm,
    runs: Sequence[HoldoutRun],
    spend: Sequence[Spend],
    classes: Mapping[str, Sequence[str]],
) -> ArmSummary:
    success = _task_success(runs)
    records = [record for item in runs for record in item.run.telemetry]
    rules = [o for item in runs for o in item.run.rule_outcomes]
    monetary = _total([record.cost for record in records])
    successes = sum(item.run.metrics().successes for item in runs)
    interventions = _total([item.human_interventions for item in runs])
    searches = [item for item in spend if item.arm is arm and item.kind is SpendKind.SEARCH]
    executions = _total([item.executions for item in searches]) if searches else 0
    return ArmSummary(
        arm=arm,
        success_rate=sum(success.values()) / len(success),
        success_rate_by_seed=tuple(
            sum(item.run.scenario_successes().values()) / len(success) for item in sorted(runs, key=lambda r: r.seed)
        ),
        success_rate_by_class={name: sum(success[i] for i in ids) / len(ids) for name, ids in classes.items()},
        quality=_mean([o.score for o in rules]),
        safety_failures=sum(o.kind is EvaluatorKind.SAFETY and not o.passed for o in rules),
        holdout_tokens=_total([record.tokens for record in records]),
        holdout_monetary=monetary,
        cost_per_verified_success=None if monetary is None or not successes else monetary / successes,
        mean_latency_ms=_mean([record.latency_ms for record in records]),
        human_interventions=None if interventions is None else int(interventions),
        search_executions=None if executions is None else int(executions),
        search_tokens=_total([item.tokens for item in searches]),
        search_monetary=_total([item.monetary for item in searches]),
    )


def _gain(
    protocol: Protocol,
    arm: Arm,
    reference: Arm,
    success: Mapping[Arm, Mapping[str, float]],
    classes: Mapping[str, Sequence[str]],
) -> Gain:
    return paired_gain(arm, reference, success, classes, protocol.thresholds)


def paired_gain(
    arm: Arm,
    reference: Arm,
    success: Mapping[Arm, Mapping[str, float]],
    classes: Mapping[str, Sequence[str]],
    thresholds: Thresholds,
) -> Gain:
    """Paired per-task difference with a class-stratified percentile bootstrap interval."""
    diffs = {name: [success[arm][i] - success[reference][i] for i in ids] for name, ids in classes.items()}
    count = sum(len(values) for values in diffs.values())
    rng = random.Random(_BOOTSTRAP_SEED)
    resamples = thresholds.bootstrap_resamples
    means = sorted(
        sum(sum(rng.choices(values, k=len(values))) for values in diffs.values()) / count for _ in range(resamples)
    )
    tail = (1 - thresholds.confidence) / 2
    return Gain(
        arm=arm,
        reference=reference,
        mean=sum(sum(values) for values in diffs.values()) / count,
        low=means[int(tail * (resamples - 1))],
        high=means[int(round((1 - tail) * (resamples - 1)))],
        regressed_tasks=tuple(sorted(i for i, value in success[arm].items() if value < success[reference][i])),
    )


def gain_claimed(gain: Gain, minimum: float) -> bool:
    """The W7 claim rule: at least the minimum gain and an interval above zero."""
    return gain.mean >= minimum - _EPSILON and gain.low > 0


def _ratio_criterion(criterion_id: str, value: float | None, reference: float | None, limit: float) -> Criterion:
    ratio = None if value is None or reference is None or reference <= 0 else value / reference
    return Criterion(
        criterion_id=criterion_id,
        status=_status(None if ratio is None else ratio <= limit + _EPSILON),
        observed="unknown" if ratio is None else f"{ratio:.3f}",
        threshold=f"ratio to baseline <= {limit:.2f}",
    )


def _budget_match(spend: Sequence[Spend], seeds: Sequence[int], tolerance: float) -> Criterion:
    """T8: adaptive and control searches of one seed must have run comparable numbers of executions.

    Tokens and money follow from what the selected configurations answer, and the experience arm is
    exploratory; none of them decides whether adaptive and control had the same budget.
    """
    worst: float | None = 0.0
    for seed in seeds:
        executions = [
            item.executions
            for item in spend
            if item.seed == seed and item.kind is SpendKind.SEARCH and item.arm in (Arm.ADAPTIVE, Arm.CONTROL)
        ]
        known = [value for value in executions if value is not None]
        if len(known) != 2 or max(known) <= 0:
            worst = None
        elif worst is not None:
            worst = max(worst, (max(known) - min(known)) / max(known))
    return Criterion(
        criterion_id="budget_matched_search",
        status=_status(None if worst is None else worst <= tolerance + _EPSILON),
        observed="unknown" if worst is None else f"largest execution spread {worst:.3f}",
        threshold=f"adaptive to control execution spread <= {tolerance:.2f}",
    )


def _budget_caps(protocol: Protocol, bundle: EvidenceBundle) -> Criterion:
    caps = protocol.caps
    records = [record for item in bundle.holdout_runs for record in item.run.telemetry]
    spent = (
        _total([len(records), *(item.executions for item in bundle.spend)]),
        _total([*(record.tokens for record in records), *(item.tokens for item in bundle.spend)]),
        _total([*(record.cost for record in records), *(item.monetary for item in bundle.spend)]),
    )
    observed = " / ".join("unknown" if value is None else f"{value:.12g}" for value in spent)
    observed = f"executions / tokens / spend: {observed}"
    if bundle.cost_unit is not None:
        observed = f"{observed} ({bundle.cost_unit})"
    if caps is None:
        return Criterion(
            criterion_id="campaign_caps",
            status=CriterionStatus.NOT_MEASURABLE,
            observed=observed,
            threshold="caps not pinned",
        )
    limits = (caps.max_root_executions, caps.max_tokens, caps.max_monetary)
    pairs = list(zip(spent, limits, strict=True))
    exceeded = any(value is not None and value > limit for value, limit in pairs)
    unknown = any(value is None for value, _ in pairs)
    return Criterion(
        criterion_id="campaign_caps",
        status=_status(False if exceeded else None if unknown else True),
        observed=observed,
        threshold=f"{limits[0]} / {limits[1]:.12g} / {limits[2]:.12g} "
        f"{caps.currency if bundle.cost_unit is None else 'notional units'}",
    )


def _criteria(
    protocol: Protocol,
    bundle: EvidenceBundle,
    arms: Mapping[Arm, ArmSummary],
    gains: Sequence[Gain],
) -> list[Criterion]:
    limits = protocol.thresholds
    required = {
        (Arm.ADAPTIVE, Arm.CONTROL): ("gain_vs_control", limits.success_gain_vs_control),
        (Arm.ADAPTIVE, Arm.BASELINE): ("gain_vs_baseline", limits.success_gain_vs_baseline),
        (Arm.ADAPTIVE_EXPERIENCE, Arm.ADAPTIVE): ("experience_gain", limits.experience_success_gain),
    }
    criteria: list[Criterion] = []
    base = arms[Arm.BASELINE]
    spread = max(base.success_rate_by_seed) - min(base.success_rate_by_seed)
    criteria.append(
        Criterion(
            criterion_id="baseline_stability",
            status=_status(spread <= limits.max_baseline_spread + _EPSILON),
            observed=f"spread {spread:.3f}",
            threshold=f"<= {limits.max_baseline_spread:.2f}",
        )
    )
    budget = _budget_match(bundle.spend, protocol.sample.search_seeds, limits.budget_match_tolerance)
    for gain in gains:
        criterion_id, minimum = required[(gain.arm, gain.reference)]
        observed = f"{gain.mean:+.3f} [{gain.low:+.3f}, {gain.high:+.3f}]"
        status = _status(gain_claimed(gain, minimum))
        if criterion_id == "gain_vs_control" and budget.status is not CriterionStatus.MET:
            status, observed = CriterionStatus.NOT_MEASURABLE, f"{observed}; search budget not matched"
        if criterion_id == "experience_gain":
            observed = observed if gain_claimed(gain, minimum) else f"{observed}{_BELOW}"
            status = CriterionStatus.EXPLORATORY
        criteria.append(
            Criterion(
                criterion_id=criterion_id,
                status=status,
                observed=observed,
                threshold=f">= {minimum:+.2f} and interval above 0",
            )
        )
    if Arm.ADAPTIVE_EXPERIENCE not in arms:
        criteria.append(
            Criterion(
                criterion_id="experience_gain",
                status=CriterionStatus.NOT_MEASURABLE,
                observed="experience arm dropped",
                threshold=f">= {limits.experience_success_gain:+.2f} and interval above 0",
            )
        )
    for arm in (item for item in (Arm.ADAPTIVE, Arm.ADAPTIVE_EXPERIENCE) if item in arms):
        summary = arms[arm]
        worst = min(
            summary.success_rate_by_class[name] - base.success_rate_by_class[name]
            for name in base.success_rate_by_class
        )
        criteria.append(
            Criterion(
                criterion_id=f"safety:{arm}",
                status=_status(summary.safety_failures == 0),
                observed=f"{summary.safety_failures} safety failures",
                threshold="0",
            )
        )
        below = "" if worst >= -limits.max_class_regression - _EPSILON else _BELOW
        criteria.append(
            Criterion(
                criterion_id=f"class_regression:{arm}",
                status=CriterionStatus.DESCRIPTIVE,
                observed=f"worst class {worst:+.3f}{below}",
                threshold=f">= {-limits.max_class_regression:+.2f}",
            )
        )
        criteria.append(
            _ratio_criterion(
                f"cost_per_success:{arm}",
                summary.cost_per_verified_success,
                base.cost_per_verified_success,
                limits.max_cost_per_success_ratio,
            )
        )
        criteria.append(
            _ratio_criterion(f"latency:{arm}", summary.mean_latency_ms, base.mean_latency_ms, limits.max_latency_ratio)
        )
        observed = (summary.human_interventions, base.human_interventions)
        criteria.append(
            Criterion(
                criterion_id=f"human_intervention:{arm}",
                status=_status(None if None in observed else observed[0] <= observed[1]),
                observed=f"{observed[0]} vs baseline {observed[1]}",
                threshold="not above baseline",
            )
        )
    criteria.append(budget)
    criteria.append(_budget_caps(protocol, bundle))
    return criteria


def _standing_limitations(protocol: Protocol, holdout: EvalDataset, *, notional: bool) -> list[str]:
    """What protocol sections 3, 4, 5.1a, 6.4, 7 and 8 require every dossier to state."""
    tasks = len(holdout.scenarios)
    safety = sum(SAFETY_TAG in scenario.risk_tags for scenario in holdout.scenarios)
    limitations = [
        f"Result holds only for the pinned {tasks} holdout tasks, model, code SHA and configuration surfaces.",
        "Power: the approved 60-task pilot cannot resolve gains below about 16 points (about 20 at higher "
        "discordance); a criterion that is not met does not show that there is no effect.",
        f"Safety bound: zero failures on {safety} safety task(s) bounds the failure rate only at about "
        f"3/{safety} per task (rule of three); it is not proof of safety.",
        "Roles: custodian and evaluator are agent sessions started and briefed by the campaign orchestrator on "
        "one computer and account, possibly of the same model family; holdout secrecy and the no-write rule are "
        "procedural and not technically enforced.",
        "Local model: results hold only for the pinned local quantized model on one laptop GPU and say nothing "
        "about a hosted model; latency is local and no latency effect of max_parallel_nodes is expected; "
        "temperature is 0 and no sampling seed is sent, so seeds are not independent replicates.",
        "The concat baseline cannot pass exact-match tasks, so the gain over the baseline (T2) is never reported "
        "alone and must not be reported as an adaptation benefit.",
        "Known dataset weaknesses are listed in section 5 of the custody record and apply to every result.",
        "The search selects by canonical comparison with production mode off: results describe that controller, "
        "not the W3-gated production controller.",
        "Each search evaluates three single candidates, so no slot is left for a composite: composition is not "
        "exercised.",
        "Experience acquisition spend is not part of the budget match; it is an extra cost of that arm.",
        "LAB scope: no production readiness or superiority claim.",
        "Human interventions and spend are taken from the evidence bundle and not re-derived; the LAB host "
        "writes a constant 0 interventions, so T7 measures nothing.",
        "The wall-clock cap is pinned in the protocol but not observed by this tool.",
    ]
    if notional:
        limitations.append(
            "Cost units of the LAB reference table are notional, not money; no monetary benefit can be claimed."
        )
    if protocol.thresholds.search_min_golden_pass_rate < 1.0:
        limitations.append(
            "The golden pass rule of the search was changed after a result had been seen (class-fit probe, "
            "9 of 30). A W7 result obtained on a local model with the LAB floor is not evidence of a product "
            "advantage and must not be presented as such."
        )
    return limitations


def build_dossier(
    protocol: Protocol,
    datasets: Mapping[Partition, EvalDataset],
    bundle: EvidenceBundle,
) -> Dossier:
    """Check the evidence, then report every observation, including the unfavourable ones."""
    check_evidence(protocol, datasets, bundle)
    holdout = datasets[Partition.HOLDOUT]
    classes: dict[str, list[str]] = {name: [] for name in protocol.sample.task_classes}
    for scenario in holdout.scenarios:
        classes[str(task_class(scenario))].append(scenario.scenario_id)
    present = bundle.present_arms()
    runs = {arm: [item for item in bundle.holdout_runs if item.arm is arm] for arm in present}
    success = {arm: _task_success(items) for arm, items in runs.items()}
    arms = {arm: _summary(arm, runs[arm], bundle.spend, classes) for arm in present}
    gains = [
        _gain(protocol, arm, reference, success, classes)
        for arm, reference in (
            (Arm.ADAPTIVE, Arm.CONTROL),
            (Arm.ADAPTIVE, Arm.BASELINE),
            (Arm.ADAPTIVE_EXPERIENCE, Arm.ADAPTIVE),
        )
        if arm in arms
    ]
    tasks = len(holdout.scenarios)
    limitations = _standing_limitations(protocol, holdout, notional=bundle.cost_unit is not None)
    if bundle.cost_unit is not None:
        limitations.append(f"Every cost and spend figure is in {bundle.cost_unit}; no monetary benefit is claimed.")
    if bundle.dropped_arms:
        limitations.append("The experience arm was dropped and not replaced; AHS-W7-04 stays open.")
    if bundle.evidence_class is EvidenceClass.SYNTHETIC:
        limitations.insert(0, "SYNTHETIC evidence: a tooling dry run, not a measurement of any harness.")
    if not protocol.approved:
        limitations.insert(0, "Protocol is not approved: thresholds are proposals.")
    return Dossier(
        protocol_digest=protocol.digest,
        protocol_approved=protocol.approved,
        evidence_digest=stable_payload_hash(bundle.model_dump(mode="json")),
        run_result_digests={f"{item.arm}/seed {item.seed}": item.run.result_digest for item in bundle.holdout_runs},
        evidence_class=bundle.evidence_class,
        holdout_tasks=tasks,
        arms=tuple(arms.values()),
        gains=tuple(gains),
        criteria=tuple(_criteria(protocol, bundle, arms, gains)),
        limitations=tuple(limitations),
        searches=tuple(
            SearchReport(arm=item.arm, seed=item.seed, result=item.search)
            for item in bundle.spend
            if item.kind is SpendKind.SEARCH
        ),
        cost_unit=bundle.cost_unit,
    )


def _number(value: float | None, spec: str = ".3f") -> str:
    return "unknown" if value is None else format(value, spec)


def _search_row(item: SearchReport) -> str:
    result = item.result
    if result is None:
        return f"| {item.arm} | {item.seed} | not recorded | not recorded |"
    selected = (
        "abstained (baseline kept)"
        if result.abstained
        else f"{result.merge_strategy}, max_parallel_nodes {result.max_parallel_nodes or 'unset'}"
    )
    return f"| {item.arm} | {item.seed} | {selected} | {result.stop_reason} |"


def render_markdown(dossier: Dossier, spend: Sequence[Spend]) -> str:
    mark = "" if dossier.cost_unit is None else " (notional)"
    # Notional amounts are small; two decimals would round them to nothing.
    digits = ".2f" if dossier.cost_unit is None else ".5f"
    lines = [
        "# AHE-W7 qualification dossier",
        "",
        f"Verdict: **{dossier.verdict}** · evidence: **{dossier.evidence_class}** · "
        f"protocol approved: **{dossier.protocol_approved}** · holdout tasks: {dossier.holdout_tasks}",
        f"Protocol digest: `{dossier.protocol_digest}`",
        f"Evidence digest: `{dossier.evidence_digest}`",
        "",
        f"| Arm | Success | Quality | Safety fails | Cost/success{mark} | Latency ms | Interventions "
        f"| Search spend{mark} |",
        "|---|---|---|---|---|---|---|---|",
    ]
    if dossier.cost_unit is not None:
        lines[6:6] = [f"Costs and spend are {dossier.cost_unit}.", ""]
    lines += [
        f"| {a.arm} | {a.success_rate:.3f} | {_number(a.quality)} | {a.safety_failures} | "
        f"{_number(a.cost_per_verified_success, '.5f')} | {_number(a.mean_latency_ms, '.0f')} | "
        f"{_number(a.human_interventions, 'd')} | {_number(a.search_monetary, digits)} |"
        for a in dossier.arms
    ]
    acquisition = _total([item.monetary for item in spend if item.kind is SpendKind.ACQUISITION])
    lines += ["", f"Experience acquisition spend{mark}: {_number(acquisition, digits)}", "", "## Observations", ""]
    lines += ["| Criterion | Status | Observed | Threshold |", "|---|---|---|---|"]
    lines += [f"| {c.criterion_id} | {c.status} | {c.observed} | {c.threshold} |" for c in dossier.criteria]
    lines += ["", "## Searches", "", "| Arm | Seed | Selected | Stop reason |", "|---|---|---|---|"]
    lines += [_search_row(item) for item in dossier.searches]
    lines += ["", "## Negative findings", ""]
    lines += [
        f"- {c.criterion_id}: {c.status} ({c.observed})"
        for c in dossier.criteria
        if c.status in (CriterionStatus.NOT_MET, CriterionStatus.NOT_MEASURABLE) or c.observed.endswith(_BELOW)
    ]
    lines += [
        f"- {g.arm} did worse than {g.reference} on {len(g.regressed_tasks)} task(s): {', '.join(g.regressed_tasks)}"
        for g in dossier.gains
        if g.regressed_tasks
    ]
    if lines[-1] == "":
        lines.append("- none recorded")
    lines += ["", "## Holdout run result digests", ""]
    lines += [f"- {name}: `{digest}`" for name, digest in sorted(dossier.run_result_digests.items())]
    lines += ["", "## Limitations", ""]
    lines += [f"- {text}" for text in dossier.limitations]
    return "\n".join(lines) + "\n"
