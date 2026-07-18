from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import httpx

from ..config import Settings
from .aiand import ProviderConfigError


@dataclass(frozen=True)
class NosanaCreditBalance:
    assigned_credits: Decimal
    reserved_credits: Decimal
    settled_credits: Decimal
    available_credits: Decimal


def get_nosana_credit_balance(settings: Settings) -> NosanaCreditBalance:
    if not settings.nosana_api_key:
        raise ProviderConfigError("NOSANA_API_KEY is required.")

    data = _get_balance_payload(settings)
    assigned = _decimal_field(data, "assignedCredits")
    reserved = _decimal_field(data, "reservedCredits")
    settled = _decimal_field(data, "settledCredits")
    return NosanaCreditBalance(
        assigned_credits=assigned,
        reserved_credits=reserved,
        settled_credits=settled,
        available_credits=assigned - reserved - settled,
    )


def _get_balance_payload(settings: Settings) -> dict[str, Any]:
    base_url = settings.nosana_base_url.rstrip("/")
    candidates = [
        f"{base_url}/credits/balance",
        f"{base_url}/credits",
    ]
    headers = {"Authorization": f"Bearer {settings.nosana_api_key}"}
    last_error: Exception | None = None
    with httpx.Client(timeout=settings.request_timeout_seconds) as client:
        for url in candidates:
            try:
                response = client.get(url, headers=headers)
                response.raise_for_status()
                data = response.json()
                if _has_balance_fields(data):
                    return data
            except Exception as exc:
                last_error = exc
    if last_error is not None:
        raise last_error
    raise ValueError("Nosana credit balance response did not include expected fields.")


def _has_balance_fields(data: Any) -> bool:
    return isinstance(data, dict) and {"assignedCredits", "reservedCredits", "settledCredits"} <= set(data)


def _decimal_field(data: dict[str, Any], field: str) -> Decimal:
    return Decimal(str(data[field]))
