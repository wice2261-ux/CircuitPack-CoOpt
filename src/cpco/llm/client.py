"""Small JSON client for explicitly configured OpenAI-compatible endpoints."""

import json
import os
import re
from time import perf_counter
from typing import Any, Literal
from urllib import request

from pydantic import BaseModel, Field

PROVIDER_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com",
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "glm": "https://open.bigmodel.cn/api/paas/v4",
    "kimi": "https://api.moonshot.cn/v1",
    "doubao": "https://ark.cn-beijing.volces.com/api/v3",
    "minimax": "https://api.minimax.chat/v1",
    "ollama": "http://localhost:11434/v1",
}


class LLMConfig(BaseModel):
    provider: str = "rule"
    base_url: str = ""
    api_key: str = Field(default="", repr=False)
    model: str = ""
    timeout_sec: float = Field(default=45.0, gt=0, allow_inf_nan=False)

    @classmethod
    def from_env(cls) -> "LLMConfig":
        values = {
            field: value.strip()
            for field in cls.model_fields
            if (value := os.getenv(f"CPCO_LLM_{field.upper()}")) is not None
        }
        provider = values.get("provider", "").lower() or (
            "openai" if any(values.get(field) for field in ("base_url", "api_key", "model")) else "rule"
        )
        values["provider"] = provider
        if not values.get("base_url"):
            values["base_url"] = PROVIDER_BASE_URLS.get(provider, "")
        return cls.model_validate(values)


class LLMUsage(BaseModel):
    provider: str
    model: str
    mode: Literal["rule", "api", "harness"]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0


class OpenAICompatibleClient:
    def __init__(self, config: LLMConfig):
        self.config = config

    def is_configured(self) -> bool:
        config = self.config
        return bool(config.base_url and config.model and (config.api_key or config.provider == "ollama"))

    def chat_json(self, system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], LLMUsage]:
        if not self.is_configured():
            raise ValueError("CPCO LLM endpoint is not configured")
        config = self.config
        headers = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        body = {
            "model": config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        call = request.Request(
            f"{config.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST",
        )
        started = perf_counter()
        with request.urlopen(call, timeout=config.timeout_sec) as response:
            result = json.load(response)
        latency_ms = (perf_counter() - started) * 1000.0
        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("LLM response is missing message content") from exc
        if not isinstance(content, str):
            raise ValueError("LLM message content must be a string containing a JSON object")
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content.strip(), flags=re.I | re.S)
        data = json.loads(fenced[1] if fenced else content)
        if not isinstance(data, dict):
            raise ValueError("LLM message content must contain a JSON object")
        tokens = result.get("usage") or {}
        prompt_tokens = tokens.get("prompt_tokens") or 0
        completion_tokens = tokens.get("completion_tokens") or 0
        usage = LLMUsage(
            provider=config.provider, model=result.get("model") or config.model, mode="api",
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            total_tokens=tokens.get("total_tokens", prompt_tokens + completion_tokens), latency_ms=latency_ms,
        )
        return data, usage
