"""
Bootstrap automatico multipiattaforma per Ollama:
  1. Controlla se `ollama` è installato; se manca, esegue il comando adatto al SO
     (winget su Windows, brew su macOS, script ufficiale curl su Linux/Colab/Kaggle).
  2. Verifica se il server locale (http://127.0.0.1:11434) è attivo; se spento,
     avvia `ollama serve` in background e attende che sia pronto.
  3. Scarica i modelli richiesti (`gemma3:4b` o `qwen2.5:7b`) se non presenti in cache.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Iterable, List, Optional

OLLAMA_BASE_URL = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")


def find_ollama_executable() -> Optional[str]:
    """Cerca l'eseguibile `ollama` nel PATH o nei percorsi di installazione standard."""
    found = shutil.which("ollama")
    if found:
        return found

    if sys.platform == "win32":
        candidates = [
            Path(os.getenv("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
            Path(os.getenv("ProgramFiles", "")) / "Ollama" / "ollama.exe",
        ]
        for c in candidates:
            if c.exists():
                return str(c)
    elif sys.platform == "darwin":
        for c in (Path("/opt/homebrew/bin/ollama"), Path("/usr/local/bin/ollama")):
            if c.exists():
                return str(c)
    else:
        for c in (Path("/usr/local/bin/ollama"), Path("/usr/bin/ollama")):
            if c.exists():
                return str(c)
    return None


def install_ollama_if_missing() -> str:
    """Installa Ollama automaticamente in base al sistema operativo se non è presente."""
    exe = find_ollama_executable()
    if exe:
        print(f"[OLLAMA] Già installato: {exe}")
        return exe

    print(f"[OLLAMA] Non trovato su '{sys.platform}'. Avvio installazione automatica...")
    if sys.platform == "win32":
        cmd = [
            "winget",
            "install",
            "-e",
            "--id",
            "Ollama.Ollama",
            "--silent",
            "--accept-package-agreements",
            "--accept-source-agreements",
        ]
        subprocess.run(cmd, check=True)
    elif sys.platform == "darwin":
        subprocess.run(["brew", "install", "ollama"], check=True)
    else:
        subprocess.run(
            ["sh", "-c", "curl -fsSL https://ollama.com/install.sh | sh"],
            check=True,
        )

    exe = find_ollama_executable()
    if not exe:
        raise RuntimeError(
            "Installazione di Ollama completata ma eseguibile non trovato. "
            "Riavvia il terminale o verifica il PATH."
        )
    print(f"[OLLAMA] Installazione completata: {exe}")
    return exe


def is_ollama_running(base_url: str = OLLAMA_BASE_URL, timeout: float = 2.0) -> bool:
    """Verifica se il server locale di Ollama risponde su /api/tags."""
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def start_ollama_server(
    ollama_exe: str,
    base_url: str = OLLAMA_BASE_URL,
    wait_seconds: int = 30,
) -> None:
    """Avvia `ollama serve` in background se non è già attivo e attende la prontezza."""
    if is_ollama_running(base_url):
        print(f"[OLLAMA] Server già attivo su {base_url}")
        return

    print(f"[OLLAMA] Avvio server in background (`ollama serve`) su {base_url}...")
    popen_kwargs = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "stdin": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        creationflags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )
        popen_kwargs["creationflags"] = creationflags
    else:
        popen_kwargs["start_new_session"] = True

    subprocess.Popen([ollama_exe, "serve"], **popen_kwargs)

    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if is_ollama_running(base_url):
            print(f"[OLLAMA] Server pronto su {base_url}")
            return
        time.sleep(1.0)

    raise TimeoutError(
        f"Il server Ollama non ha risposto su {base_url} entro {wait_seconds} secondi."
    )


def list_local_models(base_url: str = OLLAMA_BASE_URL) -> List[str]:
    """Restituisce l'elenco dei modelli già presenti nella cache locale di Ollama."""
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return [m.get("name", "") for m in data.get("models", [])]
    except Exception:
        return []


def ensure_ollama_model(model_name: str, ollama_exe: str) -> None:
    """Scarica `model_name` tramite `ollama pull` solo se non è già in cache."""
    installed = list_local_models()
    # Match esatto o senza tag ":latest"
    if any(m == model_name or m.split(":")[0] == model_name for m in installed):
        print(f"[OLLAMA] Modello già in cache: {model_name}")
        return

    print(f"[OLLAMA] Download modello '{model_name}' in corso (`ollama pull {model_name}`)...")
    subprocess.run([ollama_exe, "pull", model_name], check=True)
    print(f"[OLLAMA] Modello '{model_name}' pronto!")


def ensure_ollama_ready(models: Iterable[str]) -> str:
    """Esegue l'intera sequenza: verifica/installa Ollama -> avvia server -> pull modelli."""
    ollama_exe = install_ollama_if_missing()
    start_ollama_server(ollama_exe)
    seen = set()
    for m in models:
        if m and m not in seen:
            ensure_ollama_model(m, ollama_exe)
            seen.add(m)
    return ollama_exe


if __name__ == "__main__":
    from src.config import OLLAMA_GEN_MODEL

    target_model = sys.argv[1] if len(sys.argv) > 1 else OLLAMA_GEN_MODEL
    ensure_ollama_ready([target_model])
