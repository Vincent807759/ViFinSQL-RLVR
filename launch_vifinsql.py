"""Portable 1-click launcher for ViFinSQL-RLVR Local Quant & Offline Data Copilot."""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser

PROJECT_DIR = pathlib.Path(__file__).resolve().parent
SRC_DIR = PROJECT_DIR / "src"
DB_PATH = PROJECT_DIR / "data" / "vn_quant_primary.duckdb"
URL_HOME = "http://127.0.0.1:8088/"


def find_ollama_exe() -> str | None:
    which_exe = shutil.which("ollama")
    if which_exe:
        return which_exe
    candidates = [
        os.environ.get("OLLAMA_EXE", ""),
        r"D:\Programs\Ollama\ollama.exe",
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe"),
        r"C:\Program Files\Ollama\ollama.exe",
    ]
    for c in candidates:
        if c and pathlib.Path(c).is_file():
            return c
    return None


def port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def ensure_ollama_running() -> None:
    if not os.environ.get("OLLAMA_MODELS") and pathlib.Path(r"D:\OllamaModels").is_dir():
        os.environ["OLLAMA_MODELS"] = r"D:\OllamaModels"
    if port_open(11434):
        return
    ollama_exe = find_ollama_exe()
    if not ollama_exe:
        raise FileNotFoundError("Could not find 'ollama' on PATH or standard Windows install directories.")
    print(f"[ViFinSQL] Starting Ollama server ({ollama_exe})...")
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen([ollama_exe, "serve"], env=os.environ.copy(), creationflags=flags)
    for _ in range(40):
        if port_open(11434):
            print("[ViFinSQL] Ollama is ready on http://127.0.0.1:11434")
            return
        time.sleep(0.5)
    raise RuntimeError("Timed out waiting for Ollama to listen on port 11434.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch ViFinSQL Copilot")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    args = ap.parse_args()

    os.chdir(PROJECT_DIR)
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

    ensure_ollama_running()

    if port_open(8088):
        print(f"[ViFinSQL] Server already running at {URL_HOME}")
        if not args.no_browser:
            webbrowser.open(URL_HOME)
        return 0

    if not args.no_browser:
        def _open_when_ready() -> None:
            for _ in range(30):
                if port_open(8088):
                    webbrowser.open(URL_HOME)
                    return
                time.sleep(0.5)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    import uvicorn
    from vifinsql.serve_app import create_fastapi_app

    print(f"[ViFinSQL] Starting FastAPI + DuckDB Quant Copilot at {URL_HOME} ...")
    app = create_fastapi_app(
        DB_PATH,
        "http://127.0.0.1:11434",
        "vifinsql-qwen3-4b",
        timeout_s=180.0,
    )
    uvicorn.run(app, host="127.0.0.1", port=8088)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
