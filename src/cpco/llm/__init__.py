"""Natural-language and Harness interfaces for PCB constraints."""

from .client import LLMConfig, LLMUsage, OpenAICompatibleClient
from .constraints_compiler import apply_constraint_patch, build_harness_prompt, compile_constraints

__all__ = [
    "LLMConfig", "LLMUsage", "OpenAICompatibleClient", "apply_constraint_patch",
    "build_harness_prompt", "compile_constraints",
]
