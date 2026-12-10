"""
Esegue la valutazione generativa completa (OOD calibrato, No-RAG vs RAG,
Auto-Consistenza e RAGAS 0.4.3 100% reference-free) riusando gli indici
Chroma + BM25 già salvati su disco e aggiornando outputs/evaluation_report.json.
"""

import json
import time

import chromadb
import pandas as pd

from src.config import (
    CHROMA_DIR,
    EVAL_QUESTIONS_PATH,
    EVAL_REPORT_PATH,
    SIM_THRESHOLD,
    get_models,
)
from src.evaluation import (
    evaluate_no_rag_vs_rag,
    evaluate_self_consistency,
    evaluate_with_ragas,
)
from src.indexing import get_text_embeddings, load_text_chroma_and_bm25
from src.rag_chain import build_rag_chain
from src.retriever import HybridMultimodalRetriever


def main() -> None:
    t0 = time.time()
    gen_llm, _, judge_llm = get_models(backend="ollama", auto_setup_ollama=True)

    emb = get_text_embeddings()
    vs, bm25, docs = load_text_chroma_and_bm25(emb, "rag_text_index", CHROMA_DIR)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    img_col = client.get_collection("rag_image_index")

    retriever = HybridMultimodalRetriever(vs, bm25, docs, image_collection=img_col)
    rag_chain = build_rag_chain(retriever, gen_llm, sim_threshold=SIM_THRESHOLD)

    eval_df = pd.read_csv(EVAL_QUESTIONS_PATH, encoding="utf-8")
    report = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))

    # 1. Aggiorna verifica OOD con SIM_THRESHOLD = -1.5
    ood_df = eval_df[eval_df["category"] == "out_of_domain"]
    ood_details = []
    for _, row in ood_df.iterrows():
        out = retriever.retrieve_and_rerank(
            row["question"], top_k_final=5, sim_threshold=SIM_THRESHOLD, include_images=False
        )
        ood_details.append(
            {
                "id": row["id"],
                "question": row["question"],
                "max_ce_score": out.max_score,
                "rejected": out.below_threshold,
            }
        )
    ood_rate = round(sum(1 for r in ood_details if r["rejected"]) / len(ood_details), 4)
    report["retriever_evaluation"]["ood_rejection_rate"] = ood_rate
    report["retriever_evaluation"]["ood_details"] = ood_details
    print(f"[OOD] Rejection Rate (soglia {SIM_THRESHOLD}): {ood_rate:.4f}")

    # 2. Confronto No-RAG vs RAG (3 domande)
    print("\n[EVAL] Esecuzione No-RAG vs RAG su 3 domande...")
    no_rag_cmp = evaluate_no_rag_vs_rag(
        rag_chain,
        gen_llm,
        [
            "Quali sono i quattro reflection tokens di Self-RAG?",
            "Quali sono le tre azioni correttive del retrieval evaluator in CRAG?",
            "Come decide FLARE quando attivare un nuovo recupero durante la generazione?",
        ],
    )
    report["no_rag_vs_rag"] = no_rag_cmp
    for item in no_rag_cmp:
        print(f"  - {item['question']}\n    RAG: {item['rag_answer'][:160]}...")

    # 3. Auto-Consistenza su 3 coppie di parafrasi
    print("\n[EVAL] Esecuzione Self-Consistency su 3 coppie di parafrasi...")
    sc_res = evaluate_self_consistency(
        rag_chain,
        emb,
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
    report["self_consistency"] = sc_res
    sc_mean = round(sum(r["cosine_similarity"] for r in sc_res) / len(sc_res), 4)
    report["self_consistency_mean"] = sc_mean
    print(f"  Self-Consistency media (cosine BGE-M3): {sc_mean:.4f}")

    # 4. RAGAS 0.4.3 Reference-Free (3 campioni rappresentativi su CPU locale)
    print("\n[EVAL] Esecuzione RAGAS 0.4.3 (100% reference-free) con giudice Ollama...")
    ragas_scores = evaluate_with_ragas(
        rag_chain, eval_df, judge_llm=judge_llm, embeddings=emb, max_samples=3
    )
    report["ragas"] = ragas_scores
    print("  RAGAS Reference-Free:", ragas_scores)

    report["generative_eval_seconds"] = round(time.time() - t0, 1)
    EVAL_REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nReport aggiornato in {EVAL_REPORT_PATH} ({report['generative_eval_seconds']}s).")


if __name__ == "__main__":
    main()
