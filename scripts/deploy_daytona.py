from __future__ import annotations

import os
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
import sys

from daytona import CreateSandboxFromImageParams, Daytona, DaytonaConfig
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sagebrief.config import (
    DEFAULT_AIAND_SYNTHESIS_MAX_COMPLETION_TOKENS,
    DEFAULT_MAX_PARALLEL_EXTRACTIONS,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
)


SANDBOX_NAME = "sagebrief-mvp"
REMOTE_DIR = "/home/daytona/sagebrief"
REMOTE_ZIP = "/home/daytona/sagebrief.zip"
PORT = 8501

REQUIRED_ENV = (
    "DAYTONA_API_KEY",
    "AIAND_API_KEY",
    "AIAND_BASE_URL",
    "AIAND_MODEL",
    "DOUBLEWORD_API_KEY",
    "DOUBLEWORD_BASE_URL",
    "DOUBLEWORD_MODEL",
)

DEFAULTED_ENV = {
    "AIAND_SYNTHESIS_MAX_COMPLETION_TOKENS": str(DEFAULT_AIAND_SYNTHESIS_MAX_COMPLETION_TOKENS),
    "REQUEST_TIMEOUT_SECONDS": str(DEFAULT_REQUEST_TIMEOUT_SECONDS),
    "MAX_PARALLEL_EXTRACTIONS": str(DEFAULT_MAX_PARALLEL_EXTRACTIONS),
}

INCLUDE_FILES = (
    "app.py",
    "requirements.txt",
    "README.md",
    ".streamlit/config.toml",
    "schema/briefing.schema.json",
    "tests/fixtures/minimal.pdf",
    "tests/fixtures/valid_briefing.json",
)

INCLUDE_DIRS = ("src",)


def main() -> None:
    load_dotenv(ROOT / ".env", override=False)
    missing = [name for name in REQUIRED_ENV if not os.getenv(name)]
    if missing:
        raise SystemExit("Missing required environment names: " + ", ".join(missing))

    provider_env = {name: os.environ[name] for name in REQUIRED_ENV if name != "DAYTONA_API_KEY"}
    for name, value in DEFAULTED_ENV.items():
        provider_env[name] = os.getenv(name) or value
    client = Daytona(DaytonaConfig(api_key=os.environ["DAYTONA_API_KEY"]))

    print("Daytona: locating sandbox")
    sandbox = _find_sandbox(client)
    if sandbox is None:
        print("Daytona: creating sandbox")
        sandbox = client.create(
            CreateSandboxFromImageParams(
                name=SANDBOX_NAME,
                image="python:3.12-slim",
                env_vars=provider_env,
            ),
            timeout=180,
        )
    else:
        print("Daytona: reusing sandbox")
        if str(sandbox.state).lower() not in {"started", "start"}:
            sandbox.start()
            sandbox.wait_for_sandbox_start(timeout=180)
        sandbox.update_env(provider_env)

    package_path = _build_package()
    try:
        print("Daytona: uploading package")
        sandbox.fs.upload_file(str(package_path), REMOTE_ZIP, timeout=600)
        _exec_checked(
            sandbox,
            (
                "python - <<'PY'\n"
                "import shutil, zipfile\n"
                f"shutil.rmtree({REMOTE_DIR!r}, ignore_errors=True)\n"
                f"with zipfile.ZipFile({REMOTE_ZIP!r}) as zf:\n"
                f"    zf.extractall({REMOTE_DIR!r})\n"
                "PY"
            ),
            "extract package",
            timeout=120,
        )
        _exec_checked(
            sandbox,
            "python -m pip install --disable-pip-version-check -r requirements.txt",
            "install dependencies",
            cwd=REMOTE_DIR,
            timeout=300,
        )
        _exec_checked(
            sandbox,
            "sh -lc 'pkill -f \"streamlit run app.py\" || true'",
            "stop previous Streamlit",
            timeout=30,
            allow_failure=True,
        )
        _exec_checked(
            sandbox,
            (
                "sh -lc 'nohup python -m streamlit run app.py "
                "--server.address 0.0.0.0 --server.port 8501 --server.headless true "
                "> streamlit.log 2>&1 &'"
            ),
            "start Streamlit",
            cwd=REMOTE_DIR,
            env=provider_env,
            timeout=30,
        )
        preview = sandbox.create_signed_preview_url(
            PORT,
            expires_in_seconds=60 * 60 * 24,
            request_timeout=30,
        )
        url = getattr(preview, "url", str(preview))
        print("Preview URL: " + url)
        _smoke_url(url)
        print("Daytona: preview ready")
    finally:
        try:
            package_path.unlink(missing_ok=True)
        except OSError:
            pass


def _find_sandbox(client: Daytona):
    for sandbox in client.list(request_timeout=60):
        if getattr(sandbox, "name", None) == SANDBOX_NAME:
            return sandbox
    return None


def _build_package() -> Path:
    fd, name = tempfile.mkstemp(prefix="sagebrief-daytona-", suffix=".zip")
    os.close(fd)
    package_path = Path(name)
    with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in INCLUDE_FILES:
            path = ROOT / rel
            if path.exists():
                zf.write(path, rel)
        for rel_dir in INCLUDE_DIRS:
            base = ROOT / rel_dir
            for path in base.rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts:
                    zf.write(path, path.relative_to(ROOT).as_posix())
    return package_path


def _exec_checked(
    sandbox,
    command: str,
    label: str,
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
    allow_failure: bool = False,
) -> None:
    response = sandbox.process.exec(command, cwd=cwd, env=env, timeout=timeout)
    if response.exit_code != 0 and not allow_failure:
        raise RuntimeError(f"Daytona step failed: {label}; exit code {response.exit_code}")
    print(f"Daytona: {label} complete")


def _smoke_url(url: str) -> None:
    deadline = time.time() + 60
    last_error = "not ready"
    while time.time() < deadline:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "SageBrief smoke"})
            with urllib.request.urlopen(request, timeout=10) as response:
                if 200 <= response.status < 500:
                    print(f"Daytona: smoke HTTP {response.status}")
                    return
        except Exception as exc:
            last_error = type(exc).__name__
        time.sleep(3)
    raise RuntimeError("Daytona smoke test failed: " + last_error)


if __name__ == "__main__":
    main()
