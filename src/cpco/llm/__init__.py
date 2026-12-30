"""Natural-language, Harness, and 3-stage Agent closed-loop interfaces for PCB constraints."""

from .agent_loop import (
    AgentClosedLoopSummary,
    AgentMode,
    AgentReviewDecision,
    StageTokenRecord,
    apply_upstream_patch,
    apply_upstream_semantic_patch,
    build_downstream_review_dossier,
    build_upstream_digest,
    compile_upstream_semantic_contract,
    create_shared_agent_client,
    review_downstream_audit,
    summarize_midstream_advisor,
)
from .client import LLMConfig, LLMUsage, OpenAICompatibleClient
from .constraints_compiler import apply_constraint_patch, build_harness_prompt, compile_constraints

__all__ = [
    "AgentClosedLoopSummary",
    "AgentMode",
    "AgentReviewDecision",
    "LLMConfig",
    "LLMUsage",
    "OpenAICompatibleClient",
    "StageTokenRecord",
    "apply_constraint_patch",
    "apply_upstream_patch",
    "apply_upstream_semantic_patch",
    "build_downstream_review_dossier",
    "build_harness_prompt",
    "build_upstream_digest",
    "compile_constraints",
    "compile_upstream_semantic_contract",
    "create_shared_agent_client",
    "review_downstream_audit",
    "summarize_midstream_advisor",
]
