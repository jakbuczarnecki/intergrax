# © Artur Czarnecki. All rights reserved.

"""The only ADAS module a consumer outside the package may import (AHS-W8-01).

Re-exports only. The archive and journal are the port types of ``map_intelligence_evidence``; the
composition root supplies the instances.
Enforced by ``tests/unit/architecture/test_ahs_w8_adas_consumer_boundary.py``.
"""

from intergrax.runtime.adaptive.agent_design_search.archive import (
    AgentDesignArchive,
)
from intergrax.runtime.adaptive.agent_design_search.candidate_selection import (
    SelectionDecision,
)
from intergrax.runtime.adaptive.agent_design_search.consumer_contracts import (
    ADAS_CONSUMER_CONTRACT_VERSION,
    ADAS_PUBLIC_CONTRACTS,
    CONSUMER_CONTRACTS,
    AdasCandidateOutcome,
    AdasExperienceItem,
    AdasExperienceRequest,
    AdasExperienceResult,
    AdasPromotionProposal,
    AdasPromotionStage,
    AdasSearchRequest,
    AdasSearchResult,
    AdasSelectionOutcome,
    ConsumerContractError,
    ConsumerEvidenceClass,
    EvidenceSupply,
    IntelligenceEvidenceMap,
    IntelligencePackage,
    IntelligencePackageEvidence,
    ScenarioDesignAdvice,
    ScenarioDesignRequest,
    W7EvidenceReference,
)
from intergrax.runtime.adaptive.agent_design_search.contract_mapping import (
    from_promotion_request,
    from_recall,
    from_search_run,
    from_w2_result,
    retrieve_experience,
    to_experience_query,
    to_promotion_request,
    to_w2_objective,
)
from intergrax.runtime.adaptive.agent_design_search.experience_memory import (
    ExperienceRecall,
)
from intergrax.runtime.adaptive.agent_design_search.intelligence_evidence import (
    map_intelligence_evidence,
)
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    ArmEvidence,
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_journal import (
    PromotionOperationJournal,
)
from intergrax.runtime.adaptive.agent_design_search.resource_economics import (
    AdasResourceRecommendation,
    AdasTaskTrial,
)
from intergrax.runtime.adaptive.agent_design_search.scenario_design import (
    ScenarioResourceQuestion,
    advise_scenario_design,
    scenario_search_request,
)

__all__ = [
    "ADAS_CONSUMER_CONTRACT_VERSION",
    "ADAS_PUBLIC_CONTRACTS",
    "AdasCandidateOutcome",
    "AdasExperienceItem",
    "AdasExperienceRequest",
    "AdasExperienceResult",
    "AdasPromotionProposal",
    "AdasPromotionStage",
    "AdasResourceRecommendation",
    "AdasSearchRequest",
    "AdasSearchResult",
    "AdasSelectionOutcome",
    "AdasTaskTrial",
    "AgentDesignArchive",
    "ArmEvidence",
    "CONSUMER_CONTRACTS",
    "ConsumerContractError",
    "ConsumerEvidenceClass",
    "CriterionPreference",
    "EvidenceSupply",
    "ExperienceRecall",
    "IntelligenceEvidenceMap",
    "IntelligencePackage",
    "IntelligencePackageEvidence",
    "PromotionOperationJournal",
    "ScenarioDesignAdvice",
    "ScenarioDesignRequest",
    "ScenarioResourceQuestion",
    "SelectionCriterion",
    "SelectionDecision",
    "SelectionPolicy",
    "W7EvidenceReference",
    "advise_scenario_design",
    "from_promotion_request",
    "from_recall",
    "from_search_run",
    "from_w2_result",
    "map_intelligence_evidence",
    "retrieve_experience",
    "scenario_search_request",
    "to_experience_query",
    "to_promotion_request",
    "to_w2_objective",
]
