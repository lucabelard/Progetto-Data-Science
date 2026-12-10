"""
Pipeline di Retrieval Multimodale Ibrido e Re-ranking:
  - Fase 1: Recall Dense (BAAI/bge-m3) + Lessicale (BM25) fusi con RRF (alpha=0.6/0.4)
            + ricerca cross-modale su immagini (CLIP multilingue IT -> immagini).
  - Fase 2: Re-ranking con Cross-Encoder multilingue (mmarco-mMiniLMv2-L12-H384-v1).
  - Fase 3: Filtro a soglia (`SIM_THRESHOLD`) per gestire domande fuori contesto.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import chromadb
import numpy as np
from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import (
    CLIP_TEXT_MODEL,
    DEVICE,
    MIN_CLIP_SCORE,
    RERANKER_MODEL,
    SIM_THRESHOLD,
)
from src.indexing import tokenize_for_bm25


@dataclass
class RetrievedFigure:
    figure_id: str
    paper_title: str
    source_file: str
    page_num: int
    image_path: str
    caption: str
    clip_score: float


@dataclass
class RetrievalOutput:
    query: str
    documents: List[Document] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    figures: List[RetrievedFigure] = field(default_factory=list)
    max_score: float = -999.0
    below_threshold: bool = False


class HybridMultimodalRetriever:
    """Gestisce Dense, BM25, fusione RRF, CLIP cross-modale e Cross-Encoder re-ranking."""

    def __init__(
        self,
        vectorstore: Chroma,
        bm25: BM25Okapi,
        documents: List[Document],
        image_collection: Optional[chromadb.Collection] = None,
        load_reranker: bool = True,
        load_clip_text: bool = True,
    ) -> None:
        self.vectorstore = vectorstore
        self.bm25 = bm25
        self.documents = documents
        self.doc_by_id: Dict[str, Document] = {
            d.metadata["chunk_id"]: d for d in documents
        }
        self.image_collection = image_collection
        self.reranker: Optional[CrossEncoder] = (
            CrossEncoder(RERANKER_MODEL, device=DEVICE) if load_reranker else None
        )
        self.clip_text_model: Optional[SentenceTransformer] = (
            SentenceTransformer(CLIP_TEXT_MODEL, device=DEVICE)
            if (load_clip_text and image_collection is not None)
            else None
        )

    def retrieve_dense(self, query: str, k: int = 10) -> List[Tuple[Document, float]]:
        """Recupera i top-k chunk densi da Chroma (BAAI/bge-m3)."""
        return self.vectorstore.similarity_search_with_relevance_scores(query, k=k)

    def retrieve_bm25(self, query: str, k: int = 10) -> List[Tuple[Document, float]]:
        """Recupera i top-k chunk lessicali tramite BM25."""
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        top_idx = np.argsort(scores)[::-1][:k]
        return [
            (self.documents[i], float(scores[i]))
            for i in top_idx
            if scores[i] > 0
        ]

    def retrieve_hybrid_rrf(
        self,
        query: str,
        k_dense: int = 10,
        k_bm25: int = 10,
        top_n: int = 12,
        alpha: float = 0.6,
        rrf_k: int = 60,
    ) -> List[Tuple[Document, float]]:
        """Combina i ranking Dense e BM25 tramite Reciprocal Rank Fusion pesato."""
        dense_res = self.retrieve_dense(query, k=k_dense)
        bm25_res = self.retrieve_bm25(query, k=k_bm25)

        fused_scores: Dict[str, float] = {}
        for rank, (doc, _) in enumerate(dense_res, start=1):
            cid = doc.metadata["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + alpha * (1.0 / (rrf_k + rank))

        for rank, (doc, _) in enumerate(bm25_res, start=1):
            cid = doc.metadata["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 - alpha) * (1.0 / (rrf_k + rank))

        ranked_ids = sorted(fused_scores.keys(), key=lambda c: fused_scores[c], reverse=True)[:top_n]
        return [(self.doc_by_id[cid], fused_scores[cid]) for cid in ranked_ids if cid in self.doc_by_id]

    def retrieve_images(
        self,
        query: str,
        top_k: int = 2,
        min_clip_score: float = MIN_CLIP_SCORE,
    ) -> List[RetrievedFigure]:
        """Interroga l'indice visivo CLIP con una query in italiano."""
        if self.image_collection is None or self.clip_text_model is None:
            return []
        if self.image_collection.count() == 0:
            return []

        q_emb = self.clip_text_model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )[0].tolist()

        res = self.image_collection.query(
            query_embeddings=[q_emb],
            n_results=min(top_k, self.image_collection.count()),
            include=["metadatas", "distances"],
        )

        figures: List[RetrievedFigure] = []
        metadatas = (res.get("metadatas") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]
        for meta, dist in zip(metadatas, distances):
            # In Chroma con hnsw:space="cosine", cosine_similarity = 1 - cosine_distance
            sim = float(1.0 - dist)
            if sim >= min_clip_score:
                figures.append(
                    RetrievedFigure(
                        figure_id=meta.get("figure_id", ""),
                        paper_title=meta.get("paper_title", ""),
                        source_file=meta.get("source_file", ""),
                        page_num=int(meta.get("page_num", 0)),
                        image_path=meta.get("image_path", ""),
                        caption=meta.get("caption", ""),
                        clip_score=round(sim, 4),
                    )
                )
        return figures

    def retrieve_and_rerank(
        self,
        query: str,
        k_dense: int = 10,
        k_bm25: int = 10,
        top_n_candidates: int = 12,
        top_k_final: int = 5,
        alpha: float = 0.6,
        sim_threshold: float = SIM_THRESHOLD,
        include_images: bool = True,
    ) -> RetrievalOutput:
        """
        Esegue le 3 fasi complete:
          1. Recall ibrido (Dense + BM25 via RRF) + CLIP visivo.
          2. Re-ranking con Cross-Encoder sui top-12 candidati -> top-5.
          3. Filtro a soglia anti-allucinazione (`sim_threshold`).
        """
        candidates = self.retrieve_hybrid_rrf(
            query, k_dense=k_dense, k_bm25=k_bm25, top_n=top_n_candidates, alpha=alpha
        )
        figures = self.retrieve_images(query, top_k=2) if include_images else []

        if not candidates:
            return RetrievalOutput(
                query=query,
                documents=[],
                scores=[],
                figures=[],
                max_score=-999.0,
                below_threshold=True,
            )

        cand_docs = [doc for doc, _ in candidates]
        if self.reranker is not None:
            pairs = [(query, doc.page_content) for doc in cand_docs]
            ce_scores = self.reranker.predict(pairs, show_progress_bar=False)
            order = np.argsort(ce_scores)[::-1][:top_k_final]
            top_docs = [cand_docs[i] for i in order]
            top_scores = [float(ce_scores[i]) for i in order]
        else:
            top_docs = cand_docs[:top_k_final]
            top_scores = [float(s) for _, s in candidates[:top_k_final]]

        max_score = max(top_scores) if top_scores else -999.0
        below = max_score < sim_threshold

        return RetrievalOutput(
            query=query,
            documents=top_docs,
            scores=top_scores,
            figures=figures if not below else [],
            max_score=round(max_score, 4),
            below_threshold=below,
        )
