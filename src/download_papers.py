"""
Scaricamento automatico degli 8 paper scientifici fondamentali da arXiv in data/pdf/.
"""

import ssl
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

import certifi

from src.config import DATA_PDF_DIR, ensure_directories

ARXIV_PAPERS: List[Dict[str, str]] = [
    {
        "arxiv_id": "2005.11401",
        "filename": "2005.11401_RAG_Lewis_2020.pdf",
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "authors": "Lewis et al., 2020",
    },
    {
        "arxiv_id": "2004.04906",
        "filename": "2004.04906_DPR_Karpukhin_2020.pdf",
        "title": "Dense Passage Retrieval for Open-Domain Question Answering",
        "authors": "Karpukhin et al., 2020",
    },
    {
        "arxiv_id": "2312.10997",
        "filename": "2312.10997_RAG_Survey_Gao_2023.pdf",
        "title": "Retrieval-Augmented Generation for Large Language Models: A Survey",
        "authors": "Gao et al., 2023",
    },
    {
        "arxiv_id": "2310.11511",
        "filename": "2310.11511_SelfRAG_Asai_2023.pdf",
        "title": "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
        "authors": "Asai et al., 2023",
    },
    {
        "arxiv_id": "2401.15884",
        "filename": "2401.15884_CRAG_Yan_2024.pdf",
        "title": "Corrective Retrieval Augmented Generation (CRAG)",
        "authors": "Yan et al., 2024",
    },
    {
        "arxiv_id": "2305.14283",
        "filename": "2305.14283_FLARE_Jiang_2023.pdf",
        "title": "Active Retrieval Augmented Generation (FLARE)",
        "authors": "Jiang et al., 2023",
    },
    {
        "arxiv_id": "2310.06825",
        "filename": "2310.06825_LostInTheMiddle_Liu_2023.pdf",
        "title": "Lost in the Middle: How Language Models Use Long Contexts",
        "authors": "Liu et al., 2023",
    },
    {
        "arxiv_id": "2402.19473",
        "filename": "2402.19473_MultimodalRAG_Survey_Zhao_2024.pdf",
        "title": "Ask in Any Modality: A Comprehensive Survey on Multimodal Retrieval-Augmented Generation",
        "authors": "Zhao et al., 2024",
    },
]

PAPER_META_BY_FILE: Dict[str, Dict[str, str]] = {
    p["filename"]: p for p in ARXIV_PAPERS
}


def download_all_papers(pdf_dir: Path = DATA_PDF_DIR, pause_seconds: float = 1.0) -> List[Path]:
    """Scarica tutti gli 8 paper arXiv se non sono già presenti su disco."""
    ensure_directories()
    pdf_dir.mkdir(parents=True, exist_ok=True)
    downloaded: List[Path] = []

    headers = {
        "User-Agent": "Mozilla/5.0 (Academic-RAG-Research-Project/1.0; mailto:research@univpm.it)"
    }
    ssl_ctx = ssl.create_default_context(cafile=certifi.where())

    for paper in ARXIV_PAPERS:
        dest = pdf_dir / paper["filename"]
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"[SKIP] Già presente: {dest.name} ({dest.stat().st_size / 1024:.0f} KB)")
            downloaded.append(dest)
            continue

        url = f"https://arxiv.org/pdf/{paper['arxiv_id']}.pdf"
        print(f"[DOWNLOAD] {paper['arxiv_id']} -> {dest.name} ...")
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60, context=ssl_ctx) as resp:
            content = resp.read()
        dest.write_bytes(content)
        print(f"  Salvato ({len(content) / 1024:.0f} KB)")
        downloaded.append(dest)
        time.sleep(pause_seconds)

    print(f"\nTotale PDF pronti in {pdf_dir}: {len(downloaded)}/{len(ARXIV_PAPERS)}")
    return downloaded


if __name__ == "__main__":
    download_all_papers()
