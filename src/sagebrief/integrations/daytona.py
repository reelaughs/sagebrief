from __future__ import annotations

from ..config import Settings
from .aiand import ProviderConfigError


def confirm_daytona_auth(settings: Settings) -> bool:
    if not settings.daytona_api_key:
        raise ProviderConfigError("DAYTONA_API_KEY is required.")

    from daytona import Daytona, DaytonaConfig

    daytona = Daytona(DaytonaConfig(api_key=settings.daytona_api_key))
    iterator = daytona.list(request_timeout=settings.request_timeout_seconds)
    next(iterator, None)
    return True
