from __future__ import annotations

import json
from dataclasses import dataclass

from openai import OpenAI

from ..config import DEFAULT_AIAND_MODEL, KIMI_K27_CODE_MODEL, Settings


class ProviderConfigError(ValueError):
    pass


class ModelUnavailableError(ValueError):
    pass


@dataclass(frozen=True)
class KimiCompletion:
    content: str
    finish_reason: str | None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


def list_aiand_models(settings: Settings) -> list[str]:
    if not settings.aiand_api_key:
        raise ProviderConfigError("AIAND_API_KEY is required for model preflight.")
    if not settings.aiand_base_url:
        raise ProviderConfigError("AIAND_BASE_URL is required for model preflight.")

    client = OpenAI(
        api_key=settings.aiand_api_key,
        base_url=settings.aiand_base_url,
        timeout=settings.request_timeout_seconds,
    )
    return sorted(model.id for model in client.models.list().data if getattr(model, "id", None))


def list_aiand_kimi_models(settings: Settings) -> list[str]:
    return [
        model_id
        for model_id in list_aiand_models(settings)
        if "kimi" in model_id.lower() or "moonshot" in model_id.lower()
    ]


def confirm_aiand_model(settings: Settings, *, expected_model: str = DEFAULT_AIAND_MODEL) -> str:
    model_ids = list_aiand_models(settings)
    if expected_model not in model_ids:
        kimi_ids = [model_id for model_id in model_ids if "kimi" in model_id.lower()]
        available = ", ".join(kimi_ids or model_ids)
        raise ModelUnavailableError(
            f"{expected_model} is unavailable from ai& /v1/models. Available candidates: {available}"
        )
    return expected_model


def recorded_k27_diagnostic() -> str:
    return (
        "K2.7 Code diagnostic recorded: authentication passed; model access passed; "
        "operational warning: always-on thinking consumed bounded completion caps before visible content."
    )


def aiand_client(settings: Settings) -> OpenAI:
    if not settings.aiand_api_key:
        raise ProviderConfigError("AIAND_API_KEY is required.")
    if not settings.aiand_base_url:
        raise ProviderConfigError("AIAND_BASE_URL is required.")
    return OpenAI(
        api_key=settings.aiand_api_key,
        base_url=settings.aiand_base_url,
        timeout=max(settings.request_timeout_seconds, 300),
    )


def kimi_json_completion(
    settings: Settings,
    *,
    messages: list[dict[str, str]],
    response_format: dict[str, str] | None = None,
) -> KimiCompletion:
    client = aiand_client(settings)
    kwargs = {
        "model": settings.aiand_model,
        "messages": messages,
        "max_completion_tokens": settings.aiand_synthesis_max_completion_tokens,
        "temperature": 0,
    }
    if response_format is not None:
        kwargs["response_format"] = response_format
    response = client.chat.completions.create(**kwargs)
    choice = response.choices[0]
    usage = getattr(response, "usage", None)
    return KimiCompletion(
        content=choice.message.content or "",
        finish_reason=choice.finish_reason,
        prompt_tokens=getattr(usage, "prompt_tokens", None) if usage is not None else None,
        completion_tokens=getattr(usage, "completion_tokens", None) if usage is not None else None,
        total_tokens=getattr(usage, "total_tokens", None) if usage is not None else None,
    )


def parse_json_object(payload: str) -> dict:
    return json.loads(payload)
