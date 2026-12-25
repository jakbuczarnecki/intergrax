# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Federated capability catalog read model (CAPABILITY-CATALOG-1 Stage 2–5)."""

from __future__ import annotations

from intergrax.capability_catalog.candidate import (
    SCHEMA_CAPABILITY_DISCOVERY_CANDIDATE_V1,
    CapabilityDiscoveryCandidate,
)
from intergrax.capability_catalog.default_text_search import (
    CATALOG_ENTRY_TEXT_SEARCH_STRATEGY_ID,
    DefaultCatalogEntryTextSearchStrategy,
)
from intergrax.capability_catalog.discovery import discover_capability_candidates
from intergrax.capability_catalog.entry import (
    SCHEMA_CAPABILITY_CATALOG_ENTRY_V1,
    CapabilityCatalogEntry,
)
from intergrax.capability_catalog.errors import (
    CapabilityCatalogConfigurationError,
    CapabilityCatalogDiscoveryError,
    CapabilityCatalogError,
    CapabilityCatalogIdentityConflict,
    CapabilityCatalogSourceFailure,
    CapabilityGovernanceError,
    CapabilityGovernanceEvaluatorUnavailableError,
    CapabilityGovernanceExpectedEvaluatorFailure,
    CapabilityRankingError,
    CapabilityRecommendationError,
    CapabilitySearchError,
)
from intergrax.capability_catalog.federation import (
    FederatedCapabilityCatalog,
    merge_capability_catalog_entries,
)
from intergrax.capability_catalog.governance import (
    AVAILABILITY_PRESERVING_GOVERNANCE_EVALUATOR_ID,
    AvailabilityPreservingGovernanceEvaluator,
    CapabilityGovernanceDecision,
    CapabilityGovernanceEvaluator,
    govern_capability_candidates,
)
from intergrax.capability_catalog.governed_candidate import (
    SCHEMA_BLOCKED_CAPABILITY_CANDIDATE_V1,
    SCHEMA_GOVERNED_CAPABILITY_CANDIDATE_V1,
    BlockedCapabilityCandidate,
    GovernedCapabilityCandidate,
)
from intergrax.capability_catalog.governed_result import (
    SCHEMA_GOVERNED_DISCOVERY_RESULT_V1,
    GovernedDiscoveryResult,
)
from intergrax.capability_catalog.ranked_candidate import (
    SCHEMA_RANKED_CAPABILITY_CANDIDATE_V1,
    RankedCapabilityCandidate,
)
from intergrax.capability_catalog.ranking import (
    STABLE_IDENTITY_RANKER_ID,
    CapabilityRanker,
    StableIdentityRanker,
    rank_capability_candidates,
)
from intergrax.capability_catalog.recommendation import (
    DEFAULT_TOP_RANKED_RECOMMENDATION_STRATEGY_ID,
    CapabilityRecommendationStrategy,
    DefaultTopRankedCapabilityRecommendationStrategy,
    recommend_capability_candidates,
)
from intergrax.capability_catalog.recommended_capability import (
    SCHEMA_CAPABILITY_RECOMMENDATION_V1,
    CapabilityRecommendation,
)
from intergrax.capability_catalog.search import (
    CapabilitySearchStrategy,
    search_capability_candidates,
)
from intergrax.capability_catalog.searched_candidate import (
    SCHEMA_SEARCHED_CAPABILITY_CANDIDATE_V1,
    SearchedCapabilityCandidate,
)
from intergrax.capability_catalog.snapshot import (
    SCHEMA_CAPABILITY_CATALOG_SNAPSHOT_V1,
    CapabilityCatalogSnapshot,
)
from intergrax.capability_catalog.snapshot_cache import (
    IN_MEMORY_CAPABILITY_CATALOG_SNAPSHOT_CACHE_ID,
    BoundedInMemoryCapabilityCatalogSnapshotCache,
    NoOpCapabilityCatalogSnapshotCache,
    SnapshotCachingCapabilityCatalog,
    build_snapshot_cache_key,
)
from intergrax.capability_catalog.snapshot_cache_port import CapabilityCatalogSnapshotCache
from intergrax.capability_catalog.snapshot_provider import CapabilityCatalogSnapshotProvider
from intergrax.capability_catalog.source import CapabilityCatalogSource
from intergrax.capability_catalog.work_stage_discovery import (
    WorkStageCapabilityDiscoveryService,
    discover_effective_capabilities_for_work_stage,
)
from intergrax.capability_catalog.work_stage_effective import (
    SCHEMA_EFFECTIVE_CAPABILITY_SET_V1,
    SCHEMA_WORK_STAGE_CAPABILITY_DISCOVERY_EVIDENCE_V1,
    SCHEMA_WORK_STAGE_CAPABILITY_TRANSITION_EVIDENCE_V1,
    EffectiveCapabilitySet,
    WorkStageCapabilityDiscoveryEvidence,
    WorkStageCapabilityTransitionEvidence,
    compare_work_stage_effective_capabilities,
)
from intergrax.contracts.capability_catalog.federation import CapabilityCatalogFederationCompleteness

__all__ = [
    "AvailabilityPreservingGovernanceEvaluator",
    "AVAILABILITY_PRESERVING_GOVERNANCE_EVALUATOR_ID",
    "BlockedCapabilityCandidate",
    "CapabilityCatalogConfigurationError",
    "CapabilityCatalogDiscoveryError",
    "CapabilityCatalogEntry",
    "CapabilityCatalogError",
    "CapabilityCatalogIdentityConflict",
    "BoundedInMemoryCapabilityCatalogSnapshotCache",
    "CapabilityCatalogFederationCompleteness",
    "CapabilityCatalogSnapshot",
    "CapabilityCatalogSnapshotCache",
    "CapabilityCatalogSnapshotProvider",
    "IN_MEMORY_CAPABILITY_CATALOG_SNAPSHOT_CACHE_ID",
    "NoOpCapabilityCatalogSnapshotCache",
    "SnapshotCachingCapabilityCatalog",
    "build_snapshot_cache_key",
    "CapabilityCatalogSource",
    "CapabilityCatalogSourceFailure",
    "CapabilityDiscoveryCandidate",
    "CapabilityGovernanceDecision",
    "CapabilityGovernanceError",
    "CapabilityGovernanceEvaluatorUnavailableError",
    "CapabilityGovernanceExpectedEvaluatorFailure",
    "CapabilityGovernanceEvaluator",
    "CapabilityRanker",
    "CapabilityRankingError",
    "CapabilityRecommendation",
    "CapabilityRecommendationError",
    "CapabilityRecommendationStrategy",
    "CapabilitySearchError",
    "CapabilitySearchStrategy",
    "CATALOG_ENTRY_TEXT_SEARCH_STRATEGY_ID",
    "DEFAULT_TOP_RANKED_RECOMMENDATION_STRATEGY_ID",
    "DefaultCatalogEntryTextSearchStrategy",
    "DefaultTopRankedCapabilityRecommendationStrategy",
    "FederatedCapabilityCatalog",
    "GovernedCapabilityCandidate",
    "GovernedDiscoveryResult",
    "RankedCapabilityCandidate",
    "SCHEMA_BLOCKED_CAPABILITY_CANDIDATE_V1",
    "SCHEMA_CAPABILITY_CATALOG_ENTRY_V1",
    "SCHEMA_CAPABILITY_CATALOG_SNAPSHOT_V1",
    "SCHEMA_CAPABILITY_DISCOVERY_CANDIDATE_V1",
    "SCHEMA_GOVERNED_CAPABILITY_CANDIDATE_V1",
    "SCHEMA_GOVERNED_DISCOVERY_RESULT_V1",
    "SCHEMA_CAPABILITY_RECOMMENDATION_V1",
    "SCHEMA_RANKED_CAPABILITY_CANDIDATE_V1",
    "SCHEMA_SEARCHED_CAPABILITY_CANDIDATE_V1",
    "SearchedCapabilityCandidate",
    "STABLE_IDENTITY_RANKER_ID",
    "StableIdentityRanker",
    "discover_capability_candidates",
    "govern_capability_candidates",
    "merge_capability_catalog_entries",
    "rank_capability_candidates",
    "recommend_capability_candidates",
    "search_capability_candidates",
    "SCHEMA_EFFECTIVE_CAPABILITY_SET_V1",
    "SCHEMA_WORK_STAGE_CAPABILITY_DISCOVERY_EVIDENCE_V1",
    "SCHEMA_WORK_STAGE_CAPABILITY_TRANSITION_EVIDENCE_V1",
    "EffectiveCapabilitySet",
    "WorkStageCapabilityDiscoveryEvidence",
    "WorkStageCapabilityDiscoveryService",
    "WorkStageCapabilityTransitionEvidence",
    "compare_work_stage_effective_capabilities",
    "discover_effective_capabilities_for_work_stage",
]
