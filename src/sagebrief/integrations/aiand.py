from __future__ import annotations

from openai import OpenAI

from ..config import DEFAULT_AIAND_MODEL, KIMI_K27_CODE_MODEL, Settings


class ProviderConfigError(ValueError):
    pass


class ModelUnavailableError(ValueError):
    pass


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
