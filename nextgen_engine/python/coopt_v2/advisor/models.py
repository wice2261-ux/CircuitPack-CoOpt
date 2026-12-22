"""Configuration and per-decision telemetry. No credentials in exported models."""

from typing import Literal

from pydantic import Field

from ..protocol.board import ProtocolModel

AdvisorMode = Literal["off", "rule", "harness", "api"]


class AdvisorConfig(ProtocolModel):
    mode: AdvisorMode = "off"
    max_l1_calls: int = Field(default=2, ge=0)
    max_l2_calls: int = Field(default=1, ge=0)
    enable_pass0_urban: bool = False
    design_intents: list[str] = Field(default_factory=list)
    model: str = ""
    base_url: str = ""
    api_key: str = Field(default="", repr=False, exclude=True)
    timeout_s: float = Field(default=30.0, gt=0)


class TokenUsage(ProtocolModel):
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated: bool = False


class AdvisorDecisionLog(ProtocolModel):
    tier: Literal["pass0_urban", "level1_rank", "level2_equity"]
    case_signature: str
    cache_hit: bool = False
    request_payload: dict
    response_payload: dict
    applied: bool = False
    verified_improved: bool = False
    rationale: str = ""
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    elapsed_ms: float = 0.0
