from __future__ import annotations

import os
import json
import socket
import ssl
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sagebrief.config import Settings


def main() -> None:
    st.set_page_config(page_title="Doubleword Connectivity Probe", layout="wide")
    load_dotenv(ROOT / ".env", override=False)
    settings = Settings.from_env()
    status: dict[str, object] = {
        "api_key_present": bool(settings.doubleword_api_key),
        "base_url": settings.doubleword_base_url,
        "model": settings.doubleword_model,
        "base_url_exact": settings.doubleword_base_url == "https://api.doubleword.ai/v1",
        "http_proxy_present": bool(os.getenv("HTTP_PROXY")),
        "https_proxy_present": bool(os.getenv("HTTPS_PROXY")),
        "timeout_seconds": settings.request_timeout_seconds,
        "dns_status": "not_run",
        "tls_status": "not_run",
        "models_list_status": "not_run",
        "configured_model_listed": False,
        "deepest_cause": None,
    }

    st.title("Doubleword Connectivity Probe")
    st.write(f"Base URL: {settings.doubleword_base_url}")
    st.write(f"Model ID: {settings.doubleword_model}")
    st.write(f"DOUBLEWORD_API_KEY: {'present' if settings.doubleword_api_key else 'missing'}")
    st.write(f"Base URL exact: {settings.doubleword_base_url == 'https://api.doubleword.ai/v1'}")
    st.write(f"HTTP_PROXY present: {'yes' if os.getenv('HTTP_PROXY') else 'no'}")
    st.write(f"HTTPS_PROXY present: {'yes' if os.getenv('HTTPS_PROXY') else 'no'}")
    st.write(f"Timeout seconds: {settings.request_timeout_seconds}")

    host = "api.doubleword.ai"
    try:
        addresses = sorted({item[4][0] for item in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)})
        status["dns_status"] = "passed"
        status["dns_addresses"] = addresses[:6]
        st.success("DNS status: passed")
        st.write("DNS addresses: " + ", ".join(addresses[:6]))
    except Exception as exc:
        status["dns_status"] = "failed"
        status["deepest_cause"] = _deepest_cause(exc)
        _write_status(status)
        st.error("DNS status: failed")
        st.write("Deepest cause: " + _deepest_cause(exc))
        return

    try:
        context = ssl.create_default_context()
        with socket.create_connection((host, 443), timeout=15) as sock:
            with context.wrap_socket(sock, server_hostname=host) as tls_sock:
                st.success("TCP/TLS status: passed")
                st.write(f"TLS version: {tls_sock.version()}")
                status["tls_status"] = "passed"
                status["tls_version"] = tls_sock.version()
    except Exception as exc:
        status["tls_status"] = "failed"
        status["deepest_cause"] = _deepest_cause(exc)
        _write_status(status)
        st.error("TCP/TLS status: failed")
        st.write("Deepest cause: " + _deepest_cause(exc))
        return

    try:
        if not settings.doubleword_api_key:
            raise ValueError("DOUBLEWORD_API_KEY is missing")
        client = OpenAI(
            api_key=settings.doubleword_api_key,
            base_url=settings.doubleword_base_url,
            timeout=settings.request_timeout_seconds,
        )
        models = client.models.list()
        model_ids = [model.id for model in models.data if getattr(model, "id", None)]
        status["models_list_status"] = "passed"
        status["accessible_model_count"] = len(model_ids)
        status["configured_model_listed"] = settings.doubleword_model in model_ids
        _write_status(status)
        st.success("models.list status: passed")
        st.write(f"Accessible model count: {len(model_ids)}")
        st.write(f"Configured model listed: {settings.doubleword_model in model_ids}")
    except Exception as exc:
        status["models_list_status"] = "failed"
        status["deepest_cause"] = _deepest_cause(exc)
        _write_status(status)
        st.error("models.list status: failed")
        st.write("Deepest cause: " + _deepest_cause(exc))


def _deepest_cause(exc: Exception) -> str:
    seen: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and current not in seen:
        seen.append(current)
        current = current.__cause__ or current.__context__
    deepest = seen[-1]
    text = f"{type(deepest).__name__}: {deepest}".replace("\n", " ")
    return text[:300]


def _write_status(status: dict[str, object]) -> None:
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    (log_dir / "doubleword_streamlit_probe.json").write_text(
        json.dumps(status, indent=2, sort_keys=True),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
