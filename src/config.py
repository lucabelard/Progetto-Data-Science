"""
Configurazione portabile (PC Locale + Kaggle) e factory dei modelli LLM/VLM/Judge.
Rileva automaticamente ambiente, percorso dati, hardware (CUDA/CPU) e backend LLM.
"""

import os
from pathlib import Path
from typing import Tuple

import torch
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter

# Carica eventuali variabili d'ambiente da .env in locale
load_dotenv()

# 1. Rilevamento automatico ambiente e hardware
IS_KAGGLE: bool = Path("/kaggle/working").exists()
BASE_DIR: Path = (
    Path("/kaggle/working/rag-multimodale")
    if IS_KAGGLE
    else Path(__file__).resolve().parent.parent
)
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
EMBED_BATCH_SIZE: int = 32 if DEVICE == "cuda" else 8

DATA_PDF_DIR: Path = BASE_DIR / "data" / "pdf"
FIGURES_DIR: Path = BASE_DIR / "data" / "figures"
CHROMA_DIR: Path = BASE_DIR / "chroma_db"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

FIGURE_CACHE_PATH: Path = OUTPUTS_DIR / "figure_descriptions.json"
EVAL_QUESTIONS_PATH: Path = OUTPUTS_DIR / "eval_questions.csv"
EVAL_REPORT_PATH: Path = OUTPUTS_DIR / "evaluation_report.json"

# 2. Modalità LLM: "ollama" (100% locale), "openrouter" (Kaggle/cloud), "hybrid" (consigliata in locale)
LLM_BACKEND: str = "openrouter" if IS_KAGGLE else os.getenv("LLM_BACKEND", "hybrid")

# Modelli locali (Ollama) - qwen2.5:7b su GPU, gemma3:4b (leggero e veloce) su CPU
_DEFAULT_OLLAMA_MODEL = "qwen2.5:7b" if DEVICE == "cuda" else "gemma3:4b"
OLLAMA_GEN_MODEL: str = os.getenv("OLLAMA_GEN_MODEL", _DEFAULT_OLLAMA_MODEL)
OLLAMA_JUDGE_MODEL: str = os.getenv("OLLAMA_JUDGE_MODEL", _DEFAULT_OLLAMA_MODEL)
OLLAMA_VLM_MODEL: str = os.getenv("OLLAMA_VLM_MODEL", "qwen2.5vl:7b")

# Modelli remoti (OpenRouter :free)
OR_GEN_MODEL: str = os.getenv("OR_GEN_MODEL", "qwen/qwen3-14b:free")
OR_VLM_MODEL: str = os.getenv("OR_VLM_MODEL", "qwen/qwen2.5-vl-32b-instruct:free")
OR_JUDGE_MODEL: str = os.getenv("OR_JUDGE_MODEL", "meta-llama/llama-3.3-70b-instruct:free")

# Modelli di Embedding e Re-ranking
TEXT_EMBED_MODEL: str = "BAAI/bge-m3"
CLIP_IMAGE_MODEL: str = "clip-ViT-B-32"
CLIP_TEXT_MODEL: str = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
RERANKER_MODEL: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# Parametri Pipeline RAG
CHUNK_SIZE_MAIN: int = 384
CHUNK_OVERLAP_MAIN: int = 64
CHUNK_SIZE_ALT: int = 768
CHUNK_OVERLAP_ALT: int = 128

MIN_FIG_AREA_FRAC: float = 0.025
MAX_DAILY_VLM_CALLS: int = 35
MIN_CLIP_SCORE: float = 0.20
# Soglia logit del Cross-Encoder mmarco-mMiniLMv2-L12-H384-v1 (calibrata empiricamente: OOD <= -1.74, In-Domain >= -0.78)
SIM_THRESHOLD: float = -1.5

# Rate limiter per rispettare i limiti del tier :free (20 RPM, 50 RPD)
or_rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.25,  # max 15 richieste/minuto
    check_every_n_seconds=0.5,
    max_bucket_size=1,
)


def ensure_directories() -> None:
    """Crea tutte le directory di lavoro necessarie se non esistono."""
    for directory in (DATA_PDF_DIR, FIGURES_DIR, CHROMA_DIR, OUTPUTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def get_openrouter_key() -> str:
    """Recupera la API key OpenRouter da Kaggle Secrets o variabile d'ambiente."""
    if IS_KAGGLE:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("OPENROUTER_API_KEY")
    return os.getenv("OPENROUTER_API_KEY", "")


def get_models(
    backend: str = None,
    auto_setup_ollama: bool = True,
) -> Tuple[BaseChatModel, BaseChatModel, BaseChatModel]:
    """Restituisce (generator_llm, vlm_llm, judge_llm) in base all'ambiente/backend."""
    selected = (backend or LLM_BACKEND).lower()

    if selected == "ollama":
        if auto_setup_ollama:
            from src.ollama_setup import ensure_ollama_ready

            ensure_ollama_ready([OLLAMA_GEN_MODEL, OLLAMA_JUDGE_MODEL])
        from langchain_ollama import ChatOllama

        gen = ChatOllama(model=OLLAMA_GEN_MODEL, temperature=0.1)
        vlm = ChatOllama(model=OLLAMA_VLM_MODEL, temperature=0.1)
        judge = ChatOllama(model=OLLAMA_JUDGE_MODEL, temperature=0.0, format="json")
        return gen, vlm, judge

    api_key = get_openrouter_key()
    if not api_key:
        raise ValueError(
            f"Backend '{selected}' selezionato ma OPENROUTER_API_KEY non configurata. "
            "Imposta OPENROUTER_API_KEY nel file .env / Kaggle Secrets oppure usa LLM_BACKEND='ollama'."
        )

    from langchain_openai import ChatOpenAI

    def _make_openrouter(model_name: str, temperature: float) -> ChatOpenAI:
        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=temperature,
            rate_limiter=or_rate_limiter,
        )

    if selected == "hybrid":
        if auto_setup_ollama:
            from src.ollama_setup import ensure_ollama_ready

            ensure_ollama_ready([OLLAMA_GEN_MODEL])
        from langchain_ollama import ChatOllama

        gen = ChatOllama(model=OLLAMA_GEN_MODEL, temperature=0.1)
        vlm = _make_openrouter(OR_VLM_MODEL, temperature=0.1)
        judge = _make_openrouter(OR_JUDGE_MODEL, temperature=0.0)
        return gen, vlm, judge

    # Default: "openrouter" (ideale su Kaggle)
    gen = _make_openrouter(OR_GEN_MODEL, temperature=0.1)
    vlm = _make_openrouter(OR_VLM_MODEL, temperature=0.1)
    judge = _make_openrouter(OR_JUDGE_MODEL, temperature=0.0)
    return gen, vlm, judge
