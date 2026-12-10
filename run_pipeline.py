"""
Runner end-to-end del progetto RAG Multimodale su paper arXiv.
Esegue:
  1. Download degli 8 paper arXiv
  2. Estrazione multimodale (testo gerarchico + figure raster/vettoriali)
  3. Descrizione figure (VLM se configurato, altrimenti didascalie estratte)
  4. Costruzione indici Chroma (BAAI/bge-m3 + CLIP) e BM25
  5. Valutazione Retriever (Dense vs Hybrid vs Hybrid+Rerank) + OOD Rejection
  6. Studio di ablazione sul Chunking (384/64 vs 768/128)
  7. Generazione grafico comparativo (outputs/retrieval_comparison.png)
  8. (Se LLM configurato) No-RAG vs RAG, RAGAS 0.4.3 e Auto-Consistenza
  9. Salvataggio report completo in outputs/evaluation_report.json
"""

import json
import time

from src.config import (
    CHUNK_OVERLAP_ALT,
    CHUNK_OVERLAP_MAIN,
    CHUNK_SIZE_ALT,
    CHUNK_SIZE_MAIN,
    DEVICE,
    EVAL_REPORT_PATH,
    IS_KAGGLE,
    LLM_BACKEND,
    OUTPUTS_DIR,
    SIM_THRESHOLD,
    ensure_directories,
    get_models,
)
from src.download_papers import download_all_papers
from src.evaluation import (
    evaluate_no_rag_vs_rag,
    evaluate_retriever_modes,
    evaluate_self_consistency,
    evaluate_with_ragas,
    plot_retrieval_comparison,
    save_eval_questions,
)
from src.indexing import (
    build_image_chroma_index,
    build_text_and_figure_documents,
    build_text_chroma_and_bm25,
    get_text_embeddings,
)
from src.pdf_extractor import extract_all_pdfs
from src.rag_chain import build_rag_chain
from src.retriever import HybridMultimodalRetriever
from src.vision_captioner import describe_figures_with_vlm


def main() -> None:
    t0 = time.time()
    ensure_directories()
    print(f"Ambiente: {'Kaggle' if IS_KAGGLE else 'Locale'} | Device: {DEVICE} | Backend: {LLM_BACKEND}")

    # Tentativo di inizializzazione LLM/VLM/Judge (non blocca se chiave/Ollama non ancora pronti)
    gen_llm = vlm_llm = judge_llm = None
    try:
        gen_llm, vlm_llm, judge_llm = get_models()
        print("[LLM] Modelli generativi inizializzati correttamente.")
    except Exception as exc:
        print(f"[INFO] Modelli LLM/VLM non configurati in questa sessione ({exc}).")
        print("       Verranno eseguiti download, estrazione, indicizzazione, CLIP, BM25,")
        print("       valutazione del Retriever (Dense vs Hybrid vs Rerank) e ablazione Chunking.")

    # 1. Download arXiv
    download_all_papers()

    # 2. Estrazione PDF
    extraction = extract_all_pdfs()

    # 3. Descrizione figure (VLM con cache JSON o didascalie fallback)
    fig_descriptions = describe_figures_with_vlm(extraction.figures, vlm_llm=vlm_llm)

    # 4. Indici principali (384/64) + CLIP
    embeddings = get_text_embeddings()
    docs_384 = build_text_and_figure_documents(
        extraction.sections,
        extraction.figures,
        fig_descriptions,
        chunk_size=CHUNK_SIZE_MAIN,
        chunk_overlap=CHUNK_OVERLAP_MAIN,
    )
    vs_384, bm25_384, docs_384 = build_text_chroma_and_bm25(
        docs_384, embeddings, collection_name="rag_text_index", reset=True
    )
    img_col = build_image_chroma_index(extraction.figures, collection_name="rag_image_index", reset=True)

    retriever_384 = HybridMultimodalRetriever(
        vectorstore=vs_384,
        bm25=bm25_384,
        documents=docs_384,
        image_collection=img_col,
        load_reranker=True,
        load_clip_text=True,
    )

    # 5. Valutazione Retriever + OOD
    eval_df = save_eval_questions()
    eval_main = evaluate_retriever_modes(retriever_384, eval_df, k=5, sim_threshold=SIM_THRESHOLD)
    print("\n=== RISULTATI RETRIEVER (Chunk 384/64) ===")
    for mode, m in eval_main["retriever_metrics"].items():
        print(f"  {mode:34s} | HitRate@5: {m['HitRate@5']:.4f} | MRR@5: {m['MRR@5']:.4f}")
    print(f"  OOD Rejection Rate (soglia {SIM_THRESHOLD}): {eval_main['ood_rejection_rate']:.4f}")

    # Test rapido ricerca visiva CLIP in italiano
    sample_clip_query = "curva a U accuratezza posizione documento contesto Lost in the Middle"
    clip_hits = retriever_384.retrieve_images(sample_clip_query, top_k=2)
    print(f"\n[CLIP IT->IMG] Query: '{sample_clip_query}' -> {len(clip_hits)} figure trovate:")
    for fh in clip_hits:
        print(f"  - {fh.figure_id} ({fh.paper_title}, pag. {fh.page_num}) | score={fh.clip_score}")

    # 6. Studio di ablazione sul Chunking (768/128)
    print("\n=== ABLAZIONE CHUNKING (768/128) ===")
    docs_768 = build_text_and_figure_documents(
        extraction.sections,
        extraction.figures,
        fig_descriptions,
        chunk_size=CHUNK_SIZE_ALT,
        chunk_overlap=CHUNK_OVERLAP_ALT,
    )
    vs_768, bm25_768, docs_768 = build_text_chroma_and_bm25(
        docs_768, embeddings, collection_name="rag_text_index_768", reset=True
    )
    retriever_768 = HybridMultimodalRetriever(
        vectorstore=vs_768,
        bm25=bm25_768,
        documents=docs_768,
        image_collection=None,
        load_reranker=False,
        load_clip_text=False,
    )
    # Riusa lo stesso CrossEncoder già caricato in RAM
    retriever_768.reranker = retriever_384.reranker
    eval_768 = evaluate_retriever_modes(retriever_768, eval_df, k=5, sim_threshold=SIM_THRESHOLD)

    ablation_metrics = {
        "384 tok / 64 ovl": eval_main["retriever_metrics"]["Hybrid + Rerank (Cross-Encoder)"],
        "768 tok / 128 ovl": eval_768["retriever_metrics"]["Hybrid + Rerank (Cross-Encoder)"],
    }
    print("  Confronto Chunking (Hybrid + Rerank):", ablation_metrics)

    # 7. Grafico comparativo
    plot_retrieval_comparison(
        eval_main["retriever_metrics"],
        ablation_metrics=ablation_metrics,
        output_path=OUTPUTS_DIR / "retrieval_comparison.png",
    )

    # 8. Valutazione Generativa (No-RAG vs RAG, RAGAS, Auto-Consistenza) se LLM attivo
    report = {
        "environment": {"is_kaggle": IS_KAGGLE, "device": DEVICE, "llm_backend": LLM_BACKEND},
        "corpus": {
            "num_sections": len(extraction.sections),
            "num_figures": len(extraction.figures),
            "num_chunks_384": len(docs_384),
            "num_chunks_768": len(docs_768),
        },
        "retriever_evaluation": eval_main,
        "chunking_ablation": ablation_metrics,
        "clip_sample_hits": [
            {
                "figure_id": f.figure_id,
                "paper_title": f.paper_title,
                "page_num": f.page_num,
                "clip_score": f.clip_score,
            }
            for f in clip_hits
        ],
    }

    if gen_llm is not None:
        rag_chain = build_rag_chain(retriever_384, gen_llm, sim_threshold=SIM_THRESHOLD)
        try:
            report["no_rag_vs_rag"] = evaluate_no_rag_vs_rag(
                rag_chain,
                gen_llm,
                [
                    "Quali sono i quattro reflection tokens di Self-RAG?",
                    "Quali sono le tre azioni correttive del retrieval evaluator in CRAG?",
                    "Come decide FLARE quando attivare un nuovo recupero durante la generazione?",
                ],
            )
            report["self_consistency"] = evaluate_self_consistency(
                rag_chain,
                embeddings,
                [
                    (
                        "Qual è la differenza tra RAG-Sequence e RAG-Token?",
                        "In che modo RAG-Token differisce da RAG-Sequence nel paper di Lewis et al.?",
                    ),
                    (
                        "Cosa descrive il fenomeno Lost in the Middle?",
                        "Come varia l'accuratezza degli LLM in base alla posizione del documento nel contesto lungo?",
                    ),
                    (
                        "Come funziona il retrieval evaluator di CRAG?",
                        "Quali azioni intraprende Corrective RAG quando i documenti recuperati sono errati o ambigui?",
                    ),
                ],
            )
            if judge_llm is not None:
                report["ragas"] = evaluate_with_ragas(
                    rag_chain, eval_df, judge_llm=judge_llm, embeddings=embeddings, max_samples=6
                )
        except Exception as exc:
            report["generative_eval_error"] = str(exc)
            print(f"[WARN] Valutazione generativa saltata/parziale: {exc}")

    report["runtime_seconds"] = round(time.time() - t0, 1)
    EVAL_REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nReport completo salvato in {EVAL_REPORT_PATH} ({report['runtime_seconds']}s).")


if __name__ == "__main__":
    main()
