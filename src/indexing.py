"""
Chunking token-aware (BAAI/bge-m3), doppio indice Chroma persistente
(rag_text_index + rag_image_index via CLIP) e indice lessicale BM25.
"""

import pickle
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
import numpy as np
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from src.config import (
    CHROMA_DIR,
    CHUNK_OVERLAP_MAIN,
    CHUNK_SIZE_MAIN,
    CLIP_IMAGE_MODEL,
    DEVICE,
    EMBED_BATCH_SIZE,
    TEXT_EMBED_MODEL,
    ensure_directories,
)
from src.pdf_extractor import ExtractedFigure, ExtractedSection

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenizzazione minuscola alfanumerica per BM25 (preserva acronimi come BM25, FLARE, NQ)."""
    return TOKEN_RE.findall((text or "").lower())


def build_text_and_figure_documents(
    sections: List[ExtractedSection],
    figures: List[ExtractedFigure],
    figure_descriptions: Dict[str, str],
    chunk_size: int = CHUNK_SIZE_MAIN,
    chunk_overlap: int = CHUNK_OVERLAP_MAIN,
    tokenizer_name: str = TEXT_EMBED_MODEL,
) -> List[Document]:
    """
    Esegue chunking basato sui token reali di BAAI/bge-m3 rispettando i confini
    di sezione (`section_path`) e integra le descrizioni delle figure come chunk dedicati.
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer=tokenizer,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    docs: List[Document] = []
    chunk_counter = 0

    for sec in sections:
        chunks = splitter.split_text(sec.text)
        for ch in chunks:
            ch_clean = ch.strip()
            if len(ch_clean) < 30:
                continue
            chunk_counter += 1
            docs.append(
                Document(
                    page_content=ch_clean,
                    metadata={
                        "chunk_id": f"txt_{chunk_counter}",
                        "source_file": sec.source_file,
                        "paper_title": sec.paper_title,
                        "page_num": int(sec.page_num),
                        "section_path": sec.section_path,
                        "modality": "text",
                        "image_path": "",
                    },
                )
            )

    for fig in figures:
        desc = figure_descriptions.get(fig.figure_id, "").strip()
        caption_block = f"Didascalia: {fig.caption}\n" if fig.caption else ""
        content = (
            f"[FIGURA - {fig.paper_title}, Pag. {fig.page_num}]\n"
            f"{caption_block}"
            f"Descrizione visiva: {desc}"
        ).strip()
        if len(content) < 25:
            continue
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "chunk_id": f"fig_{fig.figure_id}",
                    "source_file": fig.source_file,
                    "paper_title": fig.paper_title,
                    "page_num": int(fig.page_num),
                    "section_path": f"Figure (Pag. {fig.page_num})",
                    "modality": "figure_caption",
                    "image_path": fig.image_path,
                    "caption": fig.caption,
                },
            )
        )

    print(
        f"[CHUNKING] Generati {len(docs)} documenti "
        f"(chunk_size={chunk_size}, overlap={chunk_overlap})"
    )
    return docs


def get_text_embeddings(model_name: str = TEXT_EMBED_MODEL) -> HuggingFaceEmbeddings:
    """Inizializza gli embedding multilingue BAAI/bge-m3 con normalizzazione L2."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": DEVICE},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": EMBED_BATCH_SIZE,
        },
    )


def build_text_chroma_and_bm25(
    documents: List[Document],
    embeddings: HuggingFaceEmbeddings,
    collection_name: str = "rag_text_index",
    persist_dir: Path = CHROMA_DIR,
    reset: bool = True,
) -> Tuple[Chroma, BM25Okapi, List[Document]]:
    """Indicizza i chunk testuali + descrizioni figure in Chroma persistente e in BM25."""
    ensure_directories()
    persist_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(persist_dir))
    if reset:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

    vectorstore = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )

    # Inserimento a batch per stabilità memoria su CPU/GPU
    batch_size = 128
    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        ids = [d.metadata["chunk_id"] for d in batch]
        vectorstore.add_documents(documents=batch, ids=ids)

    # Costruzione indice lessicale BM25
    tokenized_corpus = [tokenize_for_bm25(d.page_content) for d in documents]
    bm25 = BM25Okapi(tokenized_corpus)

    # Salvataggio su disco dei documenti e dell'indice BM25
    bm25_path = persist_dir / f"{collection_name}_bm25.pkl"
    with open(bm25_path, "wb") as f:
        pickle.dump({"documents": documents, "bm25": bm25}, f)

    print(
        f"[INDEX] Collezione '{collection_name}': {len(documents)} documenti indicizzati "
        f"in Chroma ({persist_dir}) + BM25."
    )
    return vectorstore, bm25, documents


def load_text_chroma_and_bm25(
    embeddings: HuggingFaceEmbeddings,
    collection_name: str = "rag_text_index",
    persist_dir: Path = CHROMA_DIR,
) -> Tuple[Chroma, BM25Okapi, List[Document]]:
    """Ricarica da disco Chroma persistente e indice BM25."""
    client = chromadb.PersistentClient(path=str(persist_dir))
    vectorstore = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )
    bm25_path = persist_dir / f"{collection_name}_bm25.pkl"
    with open(bm25_path, "rb") as f:
        payload = pickle.load(f)
    return vectorstore, payload["bm25"], payload["documents"]


def build_image_chroma_index(
    figures: List[ExtractedFigure],
    collection_name: str = "rag_image_index",
    persist_dir: Path = CHROMA_DIR,
    reset: bool = True,
) -> chromadb.Collection:
    """Indicizza gli embedding visivi CLIP (clip-ViT-B-32) delle figure estratte in Chroma."""
    ensure_directories()
    client = chromadb.PersistentClient(path=str(persist_dir))
    if reset:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    if not figures:
        print("[INDEX-IMG] Nessuna figura da indicizzare.")
        return collection

    clip_img_model = SentenceTransformer(CLIP_IMAGE_MODEL, device=DEVICE)

    valid_figs: List[ExtractedFigure] = []
    pil_images: List[Image.Image] = []
    for fig in figures:
        p = Path(fig.image_path)
        if p.exists():
            try:
                pil_images.append(Image.open(p).convert("RGB"))
                valid_figs.append(fig)
            except Exception:
                continue

    if not pil_images:
        return collection

    img_embs = clip_img_model.encode(
        pil_images,
        batch_size=EMBED_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    img_embs = np.asarray(img_embs, dtype=np.float32)

    collection.add(
        ids=[f.figure_id for f in valid_figs],
        embeddings=img_embs.tolist(),
        documents=[f.caption or f.paper_title for f in valid_figs],
        metadatas=[
            {
                "figure_id": f.figure_id,
                "source_file": f.source_file,
                "paper_title": f.paper_title,
                "page_num": int(f.page_num),
                "image_path": f.image_path,
                "caption": f.caption,
            }
            for f in valid_figs
        ],
    )
    print(f"[INDEX-IMG] Indicizzate {len(valid_figs)} figure in Chroma ('{collection_name}').")
    return collection
