from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)


def main() -> None:
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    stdout = (LOG_DIR / "stage3_review_8510.out.log").open("ab")
    stderr = (LOG_DIR / "stage3_review_8510.err.log").open("ab")
    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    subprocess.Popen(
        [
            str(python),
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.address",
            "127.0.0.1",
            "--server.port",
            "8510",
            "--server.headless",
            "true",
        ],
        cwd=ROOT,
        stdout=stdout,
        stderr=stderr,
        stdin=subprocess.DEVNULL,
        creationflags=creationflags,
        close_fds=True,
    )
    print("started http://127.0.0.1:8510")


if __name__ == "__main__":
    main()
