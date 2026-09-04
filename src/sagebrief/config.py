from __future__ import annotations

import os
from dataclasses import dataclass


KIMI_K27_CODE_MODEL = "moonshotai/kimi-k2.7-code"
DEFAULT_AIAND_MODEL = KIMI_K27_CODE_MODEL
DEFAULT_AIAND_BASE_URL = "https://api.aiand.com/v1"
DEFAULT_DOUBLEWORD_BASE_URL = "https://api.doubleword.ai/v1"
DEFAULT_DOUBLEWORD_MODEL = "Qwen/Qwen3-VL-235B-A22B-Instruct-FP8"
DEFAULT_NOSANA_BASE_URL = "https://dashboard.k8s.prd.nos.ci/api"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 90
DEFAULT_MAX_PARALLEL_EXTRACTIONS = 4
DEFAULT_AIAND_SYNTHESIS_MAX_COMPLETION_TOKENS = 32768
DEFAULT_STAGE3_PROVIDER = "aiand"


@dataclass(frozen=True)
class Settings:
    daytona_api_key: str | None
    aiand_api_key: str | None
    aiand_base_url: str | None
    aiand_model: str
    doubleword_api_key: str | None
    doubleword_base_url: str | None
    doubleword_model: str | None
    nosana_api_key: str | None
    nosana_base_url: str
    request_timeout_seconds: int
    max_parallel_extractions: int
    aiand_synthesis_max_completion_tokens: int
    stage3_provider: str = DEFAULT_STAGE3_PROVIDER

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            daytona_api_key=_empty_to_none(os.getenv("DAYTONA_API_KEY")),
            aiand_api_key=_empty_to_none(os.getenv("AIAND_API_KEY")),
            aiand_base_url=_empty_to_none(os.getenv("AIAND_BASE_URL")) or DEFAULT_AIAND_BASE_URL,
            aiand_model=os.getenv("AIAND_MODEL") or DEFAULT_AIAND_MODEL,
            doubleword_api_key=_empty_to_none(os.getenv("DOUBLEWORD_API_KEY")),
            doubleword_base_url=_empty_to_none(os.getenv("DOUBLEWORD_BASE_URL"))
            or DEFAULT_DOUBLEWORD_BASE_URL,
            doubleword_model=_empty_to_none(os.getenv("DOUBLEWORD_MODEL")) or DEFAULT_DOUBLEWORD_MODEL,
            nosana_api_key=_empty_to_none(os.getenv("NOSANA_API_KEY")),
            nosana_base_url=_empty_to_none(os.getenv("NOSANA_BASE_URL")) or DEFAULT_NOSANA_BASE_URL,
            request_timeout_seconds=_int_from_env(
                "REQUEST_TIMEOUT_SECONDS", DEFAULT_REQUEST_TIMEOUT_SECONDS
            ),
            max_parallel_extractions=_int_from_env(
                "MAX_PARALLEL_EXTRACTIONS", DEFAULT_MAX_PARALLEL_EXTRACTIONS
            ),
            aiand_synthesis_max_completion_tokens=_int_from_env(
                "AIAND_SYNTHESIS_MAX_COMPLETION_TOKENS",
                DEFAULT_AIAND_SYNTHESIS_MAX_COMPLETION_TOKENS,
            ),
            stage3_provider=(os.getenv("SAGEBRIEF_STAGE3_PROVIDER") or DEFAULT_STAGE3_PROVIDER).strip().lower(),
        )

    @property
    def stage3_model_id(self) -> str:
        if self.stage3_provider == "doubleword":
            return self.doubleword_model or ""
        return self.aiand_model

    def missing_provider_values(self) -> list[str]:
        missing: list[str] = []
        if not self.aiand_api_key:
            missing.append("AIAND_API_KEY")
        if not self.aiand_base_url:
            missing.append("AIAND_BASE_URL")
        if not self.doubleword_api_key:
            missing.append("DOUBLEWORD_API_KEY")
        if not self.doubleword_base_url:
            missing.append("DOUBLEWORD_BASE_URL")
        if not self.doubleword_model:
            missing.append("DOUBLEWORD_MODEL")
        if not self.nosana_api_key:
            missing.append("NOSANA_API_KEY")
        if not self.daytona_api_key:
            missing.append("DAYTONA_API_KEY")
        return missing


def _empty_to_none(value: str | None) -> str | None:
    if value is None or value.strip() == "":
        return None
    return value.strip()


def _int_from_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return int(value)
