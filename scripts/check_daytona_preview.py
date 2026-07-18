from __future__ import annotations

import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from daytona import Daytona, DaytonaConfig
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
SANDBOX_NAME = "sagebrief-mvp"
PORT = 8501


def main() -> None:
    load_dotenv(ROOT / ".env", override=False)
    client = Daytona(DaytonaConfig(api_key=os.environ["DAYTONA_API_KEY"]))
    sandbox = next(sb for sb in client.list(request_timeout=60) if getattr(sb, "name", None) == SANDBOX_NAME)
    print("state:", getattr(sandbox, "state", None))

    signed = sandbox.create_signed_preview_url(PORT, expires_in_seconds=60 * 60 * 24, request_timeout=30)
    candidates = _candidate_urls(signed.url, signed.token)
    for label, url in candidates:
        status, title = _fetch(url)
        print(f"{label}: HTTP {status}; title={title!r}")
        if status == 200 and "Streamlit" in title:
            print("usable url:", url)
            break

    log = sandbox.process.exec(
        "python -c \"from pathlib import Path; p=Path('streamlit.log'); print(p.read_text()[-2000:] if p.exists() else 'no streamlit.log')\"",
        cwd="/home/daytona/sagebrief",
        timeout=30,
    )
    print("log status:", log.exit_code)
    print(log.result[-2000:])


def _candidate_urls(url: str, token: str) -> list[tuple[str, str]]:
    parsed = urllib.parse.urlsplit(url)
    joiner = "&" if parsed.query else "?"
    return [
        ("signed bare", url),
        ("signed token query", f"{url}{joiner}token={urllib.parse.quote(token)}"),
        ("signed access_token query", f"{url}{joiner}access_token={urllib.parse.quote(token)}"),
    ]


def _fetch(url: str) -> tuple[int, str]:
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "SageBrief preview check"})
        with urllib.request.urlopen(request, timeout=15) as response:
            body = response.read(4096).decode("utf-8", errors="ignore")
            return response.status, _title(body)
    except Exception as exc:
        return 0, type(exc).__name__


def _title(html: str) -> str:
    lower = html.lower()
    start = lower.find("<title>")
    end = lower.find("</title>")
    if start == -1 or end == -1 or end < start:
        return html[:80].replace("\n", " ")
    return html[start + 7 : end].strip()


if __name__ == "__main__":
    sys.exit(main())
