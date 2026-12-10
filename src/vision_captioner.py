"""
Generazione di descrizioni tecniche dettagliate delle figure estratte tramite VLM
con cache JSON persistente (outputs/figure_descriptions.json) e budget guard giornaliero.
"""

import base64
import json
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

from src.config import FIGURE_CACHE_PATH, MAX_DAILY_VLM_CALLS, ensure_directories
from src.pdf_extractor import ExtractedFigure


def _load_cache(cache_path: Path = FIGURE_CACHE_PATH) -> Dict[str, dict]:
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_cache(cache: Dict[str, dict], cache_path: Path = FIGURE_CACHE_PATH) -> None:
    ensure_directories()
    cache_path.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _encode_image_base64(image_path: str) -> str:
    data = Path(image_path).read_bytes()
    return base64.b64encode(data).decode("utf-8")


def describe_figures_with_vlm(
    figures: List[ExtractedFigure],
    vlm_llm: Optional[BaseChatModel] = None,
    cache_path: Path = FIGURE_CACHE_PATH,
    max_daily_calls: int = MAX_DAILY_VLM_CALLS,
) -> Dict[str, str]:
    """
    Genera (o recupera dalla cache) descrizioni tecniche per ogni figura.
    Se `vlm_llm` è None o il budget giornaliero è esaurito, usa la didascalia estratta
    dal PDF come fallback deterministico senza fallire.
    """
    cache = _load_cache(cache_path)
    today_str = date.today().isoformat()
    daily_calls = sum(
        1
        for entry in cache.values()
        if isinstance(entry, dict) and entry.get("date") == today_str and entry.get("source") == "vlm"
    )

    descriptions: Dict[str, str] = {}
    new_vlm_calls = 0

    for fig in figures:
        key = fig.figure_id
        if key in cache and cache[key].get("description"):
            descriptions[key] = cache[key]["description"]
            continue

        # Fallback se VLM non fornito o budget giornaliero raggiunto
        if vlm_llm is None or daily_calls >= max_daily_calls:
            fallback_desc = (
                f"Figura estratta da '{fig.paper_title}' (pag. {fig.page_num}). "
                f"Didascalia: {fig.caption if fig.caption else 'Non rilevata.'}"
            )
            descriptions[key] = fallback_desc
            continue

        b64_img = _encode_image_base64(fig.image_path)
        prompt_text = (
            f"Sei un ricercatore NLP/ML. Analizza questa figura estratta dal paper "
            f"'{fig.paper_title}' (pagina {fig.page_num}).\n"
            f"Didascalia originale: {fig.caption or 'Nessuna didascalia trovata'}.\n\n"
            "Fornisci una descrizione tecnica precisa e concisa in italiano (massimo 150 parole) "
            "indicando: tipo di grafico o diagramma, componenti architetturali o assi e metriche, "
            "valori chiave e trend/conclusioni principali."
        )
        msg = HumanMessage(
            content=[
                {"type": "text", "text": prompt_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64_img}"},
                },
            ]
        )

        try:
            resp = vlm_llm.invoke([msg])
            desc_text = (resp.content if hasattr(resp, "content") else str(resp)).strip()
            cache[key] = {
                "figure_id": key,
                "source_file": fig.source_file,
                "paper_title": fig.paper_title,
                "page_num": fig.page_num,
                "caption": fig.caption,
                "description": desc_text,
                "source": "vlm",
                "date": today_str,
            }
            descriptions[key] = desc_text
            daily_calls += 1
            new_vlm_calls += 1
            _save_cache(cache, cache_path)
        except Exception as exc:
            print(f"[WARN] VLM fallito su {key}: {exc}. Uso didascalia come fallback.")
            descriptions[key] = (
                f"Figura estratta da '{fig.paper_title}' (pag. {fig.page_num}). "
                f"Didascalia: {fig.caption or 'Non rilevata.'}"
            )

    print(
        f"[VLM] Descrizioni pronte: {len(descriptions)} "
        f"(nuove chiamate VLM: {new_vlm_calls}, cache totale: {len(cache)}, budget oggi: {daily_calls}/{max_daily_calls})"
    )
    return descriptions
