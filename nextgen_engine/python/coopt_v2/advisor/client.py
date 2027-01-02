"""OpenAI-compatible transport and compact JSON accounting, independent of trunk."""

import json
import os
import re
from typing import Any
from urllib import request

from .models import AdvisorConfig, TokenUsage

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


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def estimate_tokens(data):
    """Approximate at four UTF-8 bytes per token, rounding up."""
    value = data if isinstance(data, str) else compact(data)
    return (len(value.encode()) + 3) // 4


def estimate_usage(system, prompt, response):
    p = estimate_tokens(system) + estimate_tokens(prompt)
    c = estimate_tokens(response)
    return TokenUsage(prompt_tokens=p, completion_tokens=c, total_tokens=p + c, estimated=True)


def parse_object(value):
    if isinstance(value, str):
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", value.strip(), flags=re.I | re.S)
        value = json.loads(fenced[1] if fenced else value)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    compact(value)  # Reject non-finite numbers before logging.
    return value


class OpenAICompatibleClient:
    """A responder takes the decoded user payload and returns a patch or API envelope."""

    def __init__(self, config: AdvisorConfig, responder=None):
        self.responder = responder
        self.provider = os.getenv("CPCO_LLM_PROVIDER", "").strip().lower() or "openai"
        self.model = config.model or os.getenv("CPCO_LLM_MODEL", "").strip()
        self.api_key = config.api_key or os.getenv("CPCO_LLM_API_KEY", "").strip()
        self.base_url = (config.base_url or os.getenv("CPCO_LLM_BASE_URL", "").strip()
                         or PROVIDER_BASE_URLS.get(self.provider, ""))
        self.timeout_s = config.timeout_s

    def _post_chat(self, body: dict[str, Any]) -> dict[str, Any]:
        if not (self.base_url and self.model and (self.api_key or self.provider == "ollama")):
            raise ValueError("CPCO LLM endpoint is not configured")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        call = request.Request(f"{self.base_url.rstrip('/')}/chat/completions",
                               data=compact(body).encode(), headers=headers)
        with request.urlopen(call, timeout=self.timeout_s) as response:
            return parse_object(json.load(response))

    def chat_with_tools(
        self, system_prompt: str, messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None, *, tool_choice: str = "auto",
    ) -> tuple[dict[str, Any], TokenUsage]:
        """Return the assistant message intact so tool calls survive the round trip."""
        prompt = dict(messages=messages, tools=tools or [], tool_choice=tool_choice)
        if self.responder is not None:
            result = parse_object(self.responder({"system": system_prompt, **prompt}))
            if "choices" not in result:
                message = result
                if "tool_calls" not in result and result.get("role") != "assistant":
                    message = {"role": "assistant", "content": compact(result)}
                return message, estimate_usage(system_prompt, prompt, message)
        else:
            body = dict(model=self.model, temperature=0,
                        messages=[dict(role="system", content=system_prompt), *messages])
            if tools:
                body.update(tools=tools, tool_choice=tool_choice)
            else:
                body["response_format"] = {"type": "json_object"}
            result = self._post_chat(body)
        try:
            message = parse_object(result["choices"][0]["message"])
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError("Missing assistant chat message") from exc
        usage = result.get("usage")
        if not isinstance(usage, dict) or not usage:
            return message, estimate_usage(system_prompt, prompt, message)
        p, c = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        return message, TokenUsage(prompt_tokens=p, completion_tokens=c, total_tokens=usage.get("total_tokens", p + c))

    def chat_json(self, system_prompt: str, user_prompt: str | dict) -> tuple[dict, TokenUsage]:
        prompt = user_prompt if isinstance(user_prompt, str) else compact(user_prompt)
        if self.responder is not None:
            result = parse_object(self.responder(json.loads(prompt)))
            if "choices" not in result:
                return result, estimate_usage(system_prompt, prompt, result)
        else:
            body = dict(model=self.model, response_format={"type": "json_object"}, temperature=0,
                        messages=[dict(role="system", content=system_prompt), dict(role="user", content=prompt)])
            result = self._post_chat(body)
        try:
            data = parse_object(result["choices"][0]["message"]["content"])
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError("Missing JSON chat message") from exc
        usage = result.get("usage")
        if not isinstance(usage, dict) or not usage:
            return data, estimate_usage(system_prompt, prompt, data)
        p, c = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        return data, TokenUsage(prompt_tokens=p, completion_tokens=c, total_tokens=usage.get("total_tokens", p + c))
