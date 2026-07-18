from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sagebrief.config import DEFAULT_AIAND_MODEL, KIMI_K27_CODE_MODEL, Settings
from sagebrief.integrations.aiand import (
    confirm_aiand_model,
    list_aiand_kimi_models,
    recorded_k27_diagnostic,
)
from sagebrief.integrations.daytona import confirm_daytona_auth
from sagebrief.integrations.doubleword import (
    confirm_doubleword_model,
    smoke_doubleword_json_mode,
    smoke_doubleword_strict_json_prompt,
)
from sagebrief.integrations.nosana import NosanaCreditBalance, get_nosana_credit_balance


REQUIRED_CREDENTIALS = (
    "DAYTONA_API_KEY",
    "AIAND_API_KEY",
    "DOUBLEWORD_API_KEY",
    "NOSANA_API_KEY",
)

PROVIDER_CREDENTIALS = {
    "aiand": ("AIAND_API_KEY",),
    "doubleword": ("DOUBLEWORD_API_KEY",),
    "nosana": ("NOSANA_API_KEY",),
    "daytona": ("DAYTONA_API_KEY",),
}


@dataclass
class ProviderStatus:
    name: str
    passed: bool = False
    details: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def main() -> int:
    args = _parse_args()
    load_dotenv(ROOT / ".env", override=False)
    settings = Settings.from_env()
    secret_values = _secret_values()

    statuses: list[ProviderStatus] = []
    providers = _selected_providers(args.provider)
    required_credentials = _required_credentials(providers)
    missing = [name for name in required_credentials if not os.getenv(name)]
    if missing:
        status = ProviderStatus("credentials", passed=False)
        status.errors.append("Missing required credential names: " + ", ".join(missing))
        statuses.append(status)
        _print_report(statuses, settings, [], None, None, secret_values, providers)
        return 2

    credential_status = ProviderStatus("credentials", passed=True)
    credential_status.details.append("Required credential names are present for selected provider check.")
    statuses.append(credential_status)

    kimi_ids: list[str] = []
    json_mode_works: bool | None = None
    credit_balance: NosanaCreditBalance | None = None

    if "aiand" in providers:
        aiand_status, kimi_ids = _run_aiand(settings, secret_values)
        statuses.append(aiand_status)

    if "doubleword" in providers:
        doubleword_status, json_mode_works = _run_doubleword(settings, secret_values)
        statuses.append(doubleword_status)

    if "nosana" in providers:
        nosana_status, credit_balance = _run_nosana(settings, secret_values)
        statuses.append(nosana_status)

    if "daytona" in providers:
        daytona_status = _run_daytona(settings, secret_values)
        statuses.append(daytona_status)

    _print_report(statuses, settings, kimi_ids, json_mode_works, credit_balance, secret_values, providers)
    return 0 if all(status.passed for status in statuses) else 1


def _run_aiand(settings: Settings, secret_values: list[str]) -> tuple[ProviderStatus, list[str]]:
    status = ProviderStatus("ai&")
    kimi_ids: list[str] = []
    try:
        kimi_ids = list_aiand_kimi_models(settings)
        selected_model = settings.aiand_model or DEFAULT_AIAND_MODEL
        confirm_aiand_model(settings, expected_model=selected_model)
        status.passed = True
        status.details.append("Kimi model listing and selected model confirmation passed.")
        if selected_model == KIMI_K27_CODE_MODEL:
            status.details.append(recorded_k27_diagnostic())
    except Exception as exc:
        status.errors.append(_sanitize_error(exc, secret_values))
    return status, kimi_ids


def _run_doubleword(settings: Settings, secret_values: list[str]) -> tuple[ProviderStatus, bool | None]:
    status = ProviderStatus("Doubleword")
    json_mode_works: bool | None = None
    try:
        listed, model_ids, list_error = confirm_doubleword_model(settings)
        if listed:
            status.details.append(f"Model list returned {len(model_ids)} accessible model ID(s).")
        elif list_error:
            status.details.append("Model list endpoint unavailable; falling back to configured-model smoke.")
            status.details.append(_sanitize_text(list_error, secret_values))

        try:
            json_mode_works = smoke_doubleword_json_mode(settings)
        except Exception as json_exc:
            json_mode_works = False
            status.details.append("JSON mode smoke failed; strict JSON prompt fallback will be used.")
            status.details.append(_sanitize_error(json_exc, secret_values))
            if not smoke_doubleword_strict_json_prompt(settings):
                raise ValueError("Doubleword strict JSON prompt smoke did not return expected JSON.")

        if json_mode_works is True:
            status.details.append("JSON mode smoke passed.")
        else:
            status.details.append("Strict JSON prompt smoke passed.")
        status.passed = True
    except Exception as exc:
        status.errors.append(_sanitize_error(exc, secret_values))
    return status, json_mode_works


def _run_nosana(settings: Settings, secret_values: list[str]) -> tuple[ProviderStatus, NosanaCreditBalance | None]:
    status = ProviderStatus("Nosana")
    try:
        balance = get_nosana_credit_balance(settings)
        status.passed = True
        status.details.append("Credit balance retrieved.")
        return status, balance
    except Exception as exc:
        status.errors.append(_sanitize_error(exc, secret_values))
        return status, None


def _run_daytona(settings: Settings, secret_values: list[str]) -> ProviderStatus:
    status = ProviderStatus("Daytona")
    try:
        confirm_daytona_auth(settings)
        status.passed = True
        status.details.append("Authentication confirmed via sandbox list call; no sandbox created.")
    except Exception as exc:
        status.errors.append(_sanitize_error(exc, secret_values))
    return status


def _print_report(
    statuses: list[ProviderStatus],
    settings: Settings,
    kimi_ids: list[str],
    json_mode_works: bool | None,
    credit_balance: NosanaCreditBalance | None,
    secret_values: list[str],
    providers: list[str],
) -> None:
    print("Provider preflight report")
    print("Selected checks: " + ", ".join(providers))
    print("")
    for status in statuses:
        print(f"{status.name}: {'PASS' if status.passed else 'FAIL'}")
        for detail in status.details:
            print(f"  - {_sanitize_text(detail, secret_values)}")
        for error in status.errors:
            print(f"  - error: {_sanitize_text(error, secret_values)}")

    if "aiand" in providers:
        print("")
        print("Accessible ai& Kimi model IDs:")
        if kimi_ids:
            for model_id in kimi_ids:
                print(f"  - {model_id}")
        else:
            print("  - none returned")

    if "doubleword" in providers:
        print("")
        print(f"Selected Doubleword model: {settings.doubleword_model}")
        if json_mode_works is None:
            print("Doubleword JSON mode: not confirmed")
        else:
            print(f"Doubleword JSON mode: {'works' if json_mode_works else 'fallback required'}")

    if "nosana" in providers:
        print("")
        print("Nosana credit balance:")
        if credit_balance is None:
            print("  - unavailable")
        else:
            print(f"  - assigned: {credit_balance.assigned_credits}")
            print(f"  - reserved: {credit_balance.reserved_credits}")
            print(f"  - settled: {credit_balance.settled_credits}")
            print(f"  - available: {credit_balance.available_credits}")

    failed = [status.name for status in statuses if not status.passed]
    print("")
    if failed:
        print("Recommended next action: resolve failed provider checks: " + ", ".join(failed))
    else:
        print("Recommended next action: proceed to Stage 2 Doubleword section extraction.")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sanitized SageBrief provider preflight checks.")
    parser.add_argument(
        "--provider",
        choices=("all", "aiand", "doubleword", "nosana", "daytona"),
        default="all",
        help="Limit preflight to a single provider.",
    )
    return parser.parse_args()


def _selected_providers(provider: str) -> list[str]:
    if provider == "all":
        return ["aiand", "doubleword", "nosana", "daytona"]
    return [provider]


def _required_credentials(providers: list[str]) -> tuple[str, ...]:
    credentials: list[str] = []
    for provider in providers:
        credentials.extend(PROVIDER_CREDENTIALS[provider])
    return tuple(dict.fromkeys(credentials))


def _secret_values() -> list[str]:
    values: list[str] = []
    for name in REQUIRED_CREDENTIALS:
        value = os.getenv(name)
        if value:
            values.append(value)
    return values


def _sanitize_error(exc: Exception, secret_values: list[str]) -> str:
    return _sanitize_text(f"{type(exc).__name__}: {exc}", secret_values)


def _sanitize_text(text: str, secret_values: list[str]) -> str:
    sanitized = text
    for value in secret_values:
        if value:
            sanitized = sanitized.replace(value, "[redacted]")
    sanitized = re.sub(r"sk-[A-Za-z0-9_\-]{8,}", "sk-[redacted]", sanitized)
    sanitized = re.sub(r"Bearer\s+[A-Za-z0-9_\-\.]+", "Bearer [redacted]", sanitized, flags=re.I)
    return sanitized


if __name__ == "__main__":
    raise SystemExit(main())
