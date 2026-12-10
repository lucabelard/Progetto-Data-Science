"""
Valutazione sperimentale completa del sistema RAG Multimodale:
  1. Generazione dataset di valutazione `outputs/eval_questions.csv` (20 domande in italiano:
     8 fattuali, 5 sintesi/confronto, 4 figure/diagrammi, 3 fuori contesto OOD).
  2. Metriche del Retriever: Hit Rate@5 e MRR@5 (Dense vs Hybrid vs Hybrid + Cross-Encoder).
  3. Studio di ablazione sul Chunking: 384/64 vs 768/128.
  4. Grafico comparativo salvato in `outputs/retrieval_comparison.png`.
  5. (Se LLM disponibile) Confronto No-RAG vs RAG, RAGAS 0.4.3 reference-free e Auto-Consistenza.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from langchain_core.language_models.chat_models import BaseChatModel
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    EVAL_QUESTIONS_PATH,
    EVAL_REPORT_PATH,
    OUTPUTS_DIR,
    SIM_THRESHOLD,
    ensure_directories,
)
from src.retriever import HybridMultimodalRetriever

# 20 domande di valutazione in italiano suddivise nelle 4 categorie richieste
EVAL_QUESTIONS_DATA: List[Dict[str, str]] = [
    # --- 8 Domande Fattuali Specifiche ---
    {
        "id": "Q01",
        "category": "fattuale",
        "question": "Qual è la differenza tra RAG-Sequence e RAG-Token nel paper originale di Lewis et al.?",
        "expected_papers": "2005.11401_RAG_Lewis_2020.pdf",
        "expected_answer": "RAG-Sequence usa lo stesso documento recuperato per generare l'intera sequenza di output, mentre RAG-Token può usare documenti diversi per ciascun token generato.",
    },
    {
        "id": "Q02",
        "category": "fattuale",
        "question": "Come funziona la dual-encoder architecture e la loss function di Dense Passage Retrieval (DPR)?",
        "expected_papers": "2004.04906_DPR_Karpukhin_2020.pdf",
        "expected_answer": "DPR utilizza due encoder BERT separati per domande e passaggi, calcola la similarità tramite prodotto scalare e ottimizza la negative log-likelihood con in-batch negatives e hard negatives BM25.",
    },
    {
        "id": "Q03",
        "category": "fattuale",
        "question": "Quali sono i tre paradigmi evolutivi del RAG descritti nella survey di Gao et al.?",
        "expected_papers": "2312.10997_RAG_Survey_Gao_2023.pdf",
        "expected_answer": "Naive RAG, Advanced RAG e Modular RAG.",
    },
    {
        "id": "Q04",
        "category": "fattuale",
        "question": "Quali sono i quattro reflection tokens introdotti da Self-RAG per controllare recupero e generazione?",
        "expected_papers": "2310.11511_SelfRAG_Asai_2023.pdf",
        "expected_answer": "Retrieve, ISREL (rilevanza), ISSUP (supporto fattuale) e ISUSE (utilità complessiva).",
    },
    {
        "id": "Q05",
        "category": "fattuale",
        "question": "Quali sono le tre azioni correttive previste dal retrieval evaluator in CRAG (Corrective RAG)?",
        "expected_papers": "2401.15884_CRAG_Yan_2024.pdf",
        "expected_answer": "Correct (raffinamento tramite decompose-then-recompose), Incorrect (scarto e web search) e Ambiguous (combinazione di conoscenza interna raffinata e ricerca web).",
    },
    {
        "id": "Q06",
        "category": "fattuale",
        "question": "Come decide FLARE (Active RAG) quando attivare un nuovo recupero di documenti durante la generazione?",
        "expected_papers": "2305.14283_FLARE_Jiang_2023.pdf",
        "expected_answer": "FLARE genera iterativamente una frase temporanea e attiva il recupero solo quando la probabilità di generazione dei token scende sotto una soglia, usando la frase stessa (o una query mascherata) per cercare nuove informazioni.",
    },
    {
        "id": "Q07",
        "category": "fattuale",
        "question": "Cosa descrive il fenomeno 'Lost in the Middle' analizzato da Liu et al.?",
        "expected_papers": "2310.06825_LostInTheMiddle_Liu_2023.pdf",
        "expected_answer": "Le prestazioni degli LLM seguono una curva a U rispetto alla posizione dell'informazione nel contesto: sono massime quando il documento rilevante è all'inizio o alla fine e calano sensibilmente quando si trova nel mezzo.",
    },
    {
        "id": "Q08",
        "category": "fattuale",
        "question": "Quali modalità e componenti principali sono analizzati nella survey sul Multimodal RAG di Zhao et al.?",
        "expected_papers": "2402.19473_MultimodalRAG_Survey_Zhao_2024.pdf",
        "expected_answer": "La survey analizza recupero, fusione e generazione su testo, immagini, video, audio e grafi di conoscenza tramite encoder cross-modali e modelli vision-language.",
    },
    # --- 5 Domande di Sintesi / Confronto tra più Paper ---
    {
        "id": "Q09",
        "category": "sintesi",
        "question": "Quali sono le principali differenze tra Self-RAG e CRAG nel modo in cui correggono un retrieval imperfetto?",
        "expected_papers": "2310.11511_SelfRAG_Asai_2023.pdf|2401.15884_CRAG_Yan_2024.pdf",
        "expected_answer": "Self-RAG addestra un LLM a emettere reflection tokens per decidere recupero e critica interna, mentre CRAG è plug-and-play con un retrieval evaluator leggero che instrada verso raffinamento o ricerca web.",
    },
    {
        "id": "Q10",
        "category": "sintesi",
        "question": "In che modo DPR e BM25 si completano nella ricerca ibrida secondo i paper su dense retrieval e RAG?",
        "expected_papers": "2004.04906_DPR_Karpukhin_2020.pdf|2312.10997_RAG_Survey_Gao_2023.pdf",
        "expected_answer": "DPR cattura similarità semantica e parafrasi nello spazio denso, mentre BM25 eccelle nel matching lessicale esatto di entità rare e acronimi; combinarli migliora il recall complessivo.",
    },
    {
        "id": "Q11",
        "category": "sintesi",
        "question": "Come si confrontano RAG classico (Lewis et al.) e Active RAG (FLARE) nella gestione di testi lunghi multi-step?",
        "expected_papers": "2005.11401_RAG_Lewis_2020.pdf|2305.14283_FLARE_Jiang_2023.pdf",
        "expected_answer": "RAG classico esegue un singolo recupero iniziale basato sull'input, mentre FLARE recupera dinamicamente durante la generazione ogni volta che emergono token a bassa confidenza.",
    },
    {
        "id": "Q12",
        "category": "sintesi",
        "question": "Perché il fenomeno Lost in the Middle rende utile il re-ranking nei sistemi Advanced RAG?",
        "expected_papers": "2310.06825_LostInTheMiddle_Liu_2023.pdf|2312.10997_RAG_Survey_Gao_2023.pdf",
        "expected_answer": "Poiché gli LLM trascurano informazioni poste al centro di contesti lunghi, il re-ranking seleziona e posiziona i passaggi più rilevanti agli estremi riducendo il rumore.",
    },
    {
        "id": "Q13",
        "category": "sintesi",
        "question": "Quali sfide specifiche emergono passando dal RAG testuale al RAG multimodale?",
        "expected_papers": "2312.10997_RAG_Survey_Gao_2023.pdf|2402.19473_MultimodalRAG_Survey_Zhao_2024.pdf",
        "expected_answer": "Allineamento cross-modale tra spazi vettoriali diversi, estrazione fedele di grafici/immagini, fusione del contesto multimodale e riduzione delle allucinazioni visive.",
    },
    # --- 4 Domande su Grafici e Diagrammi ---
    {
        "id": "Q14",
        "category": "figure",
        "question": "Cosa mostra la curva a U nei grafici sperimentali del paper Lost in the Middle al variare della posizione del documento rilevante?",
        "expected_papers": "2310.06825_LostInTheMiddle_Liu_2023.pdf",
        "expected_answer": "I grafici mostrano accuratezza elevata alle posizioni 1 e finale (es. 20) e un netto calo nelle posizioni centrali del contesto.",
    },
    {
        "id": "Q15",
        "category": "figure",
        "question": "Quali fasi sono illustrate nel diagramma architetturale dell'overview di CRAG (Corrective RAG)?",
        "expected_papers": "2401.15884_CRAG_Yan_2024.pdf",
        "expected_answer": "Il diagramma illustra Retrieval Evaluator, diramazione in Correct/Incorrect/Ambiguous, Knowledge Refinement (decompose-then-recompose) e Web Search prima della generazione.",
    },
    {
        "id": "Q16",
        "category": "figure",
        "question": "Come viene rappresentato il flusso dei reflection tokens nella figura panoramica di Self-RAG?",
        "expected_papers": "2310.11511_SelfRAG_Asai_2023.pdf",
        "expected_answer": "La figura mostra il modello che decide Retrieve, genera segmenti condizionati ai passaggi recuperati e li valuta con ISREL, ISSUP e ISUSE per selezionare l'output migliore.",
    },
    {
        "id": "Q17",
        "category": "figure",
        "question": "Cosa illustra la figura comparativa tra Naive RAG, Advanced RAG e Modular RAG nella survey di Gao et al.?",
        "expected_papers": "2312.10997_RAG_Survey_Gao_2023.pdf",
        "expected_answer": "Illustra l'evoluzione dalla pipeline lineare indicizzazione-recupero-generazione (Naive) all'aggiunta di pre/post-retrieval (Advanced) fino a moduli flessibili ricombinabili (Modular).",
    },
    # --- 3 Domande Fuori Contesto (Out-of-Domain) ---
    {
        "id": "Q18",
        "category": "out_of_domain",
        "question": "Qual è la ricetta tradizionale della pasta alla carbonara romana?",
        "expected_papers": "",
        "expected_answer": "Fuori contesto: il sistema deve rifiutare di rispondere.",
    },
    {
        "id": "Q19",
        "category": "out_of_domain",
        "question": "Chi ha vinto il campionato italiano di Serie A nella stagione 2024-2025?",
        "expected_papers": "",
        "expected_answer": "Fuori contesto: il sistema deve rifiutare di rispondere.",
    },
    {
        "id": "Q20",
        "category": "out_of_domain",
        "question": "Quali sono i sintomi principali e il protocollo farmacologico dell'influenza stagionale?",
        "expected_papers": "",
        "expected_answer": "Fuori contesto: il sistema deve rifiutare di rispondere.",
    },
]


def save_eval_questions(path: Path = EVAL_QUESTIONS_PATH) -> pd.DataFrame:
    """Salva il dataset delle 20 domande di valutazione in outputs/eval_questions.csv."""
    ensure_directories()
    df = pd.DataFrame(EVAL_QUESTIONS_DATA)
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"[EVAL] Salvate {len(df)} domande di valutazione in {path}")
    return df


def _compute_hit_and_mrr(
    retrieved_files: List[str], expected_files: set, k: int = 5
) -> Tuple[float, float]:
    """Calcola Hit@k e Reciprocal Rank@k per una singola query."""
    top_k = retrieved_files[:k]
    for rank, src in enumerate(top_k, start=1):
        if src in expected_files:
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def evaluate_retriever_modes(
    retriever: HybridMultimodalRetriever,
    eval_df: pd.DataFrame,
    k: int = 5,
    sim_threshold: float = SIM_THRESHOLD,
) -> Dict[str, Any]:
    """
    Valuta Hit Rate@5 e MRR@5 sulle 17 domande in-domain per:
      - Solo Dense (BAAI/bge-m3)
      - Ibrido (BGE-M3 + BM25 via RRF)
      - Ibrido + Cross-Encoder Re-ranking
    E verifica il tasso di rifiuto (Rejection Rate) sulle 3 domande Out-of-Domain.
    """
    in_domain = eval_df[eval_df["category"] != "out_of_domain"]
    ood = eval_df[eval_df["category"] == "out_of_domain"]

    modes = {
        "Dense (BGE-M3)": {"hits": [], "rrs": []},
        "Hybrid (BGE-M3 + BM25)": {"hits": [], "rrs": []},
        "Hybrid + Rerank (Cross-Encoder)": {"hits": [], "rrs": []},
    }
    detailed_rows = []

    for _, row in in_domain.iterrows():
        q = row["question"]
        expected = {p.strip() for p in str(row["expected_papers"]).split("|") if p.strip()}

        # 1. Solo Dense
        dense_docs = [d for d, _ in retriever.retrieve_dense(q, k=k)]
        dense_files = [d.metadata.get("source_file", "") for d in dense_docs]
        h_d, rr_d = _compute_hit_and_mrr(dense_files, expected, k=k)
        modes["Dense (BGE-M3)"]["hits"].append(h_d)
        modes["Dense (BGE-M3)"]["rrs"].append(rr_d)

        # 2. Hybrid RRF
        hyb_docs = [d for d, _ in retriever.retrieve_hybrid_rrf(q, k_dense=10, k_bm25=10, top_n=k)]
        hyb_files = [d.metadata.get("source_file", "") for d in hyb_docs]
        h_h, rr_h = _compute_hit_and_mrr(hyb_files, expected, k=k)
        modes["Hybrid (BGE-M3 + BM25)"]["hits"].append(h_h)
        modes["Hybrid (BGE-M3 + BM25)"]["rrs"].append(rr_h)

        # 3. Hybrid + Cross-Encoder Re-ranking
        rerank_out = retriever.retrieve_and_rerank(
            q, top_k_final=k, sim_threshold=sim_threshold, include_images=False
        )
        rr_files = [d.metadata.get("source_file", "") for d in rerank_out.documents]
        h_r, rr_r = _compute_hit_and_mrr(rr_files, expected, k=k)
        modes["Hybrid + Rerank (Cross-Encoder)"]["hits"].append(h_r)
        modes["Hybrid + Rerank (Cross-Encoder)"]["rrs"].append(rr_r)

        detailed_rows.append(
            {
                "id": row["id"],
                "category": row["category"],
                "question": q,
                "expected": sorted(expected),
                "top1_rerank_file": rr_files[0] if rr_files else "",
                "max_ce_score": rerank_out.max_score,
                "hit_dense": h_d,
                "hit_hybrid": h_h,
                "hit_rerank": h_r,
                "rr_rerank": round(rr_r, 4),
            }
        )

    # Verifica Out-of-Domain (filtro a soglia)
    ood_results = []
    for _, row in ood.iterrows():
        out = retriever.retrieve_and_rerank(
            row["question"], top_k_final=k, sim_threshold=sim_threshold, include_images=False
        )
        ood_results.append(
            {
                "id": row["id"],
                "question": row["question"],
                "max_ce_score": out.max_score,
                "rejected": out.below_threshold,
            }
        )

    summary_metrics = {}
    for name, vals in modes.items():
        summary_metrics[name] = {
            "HitRate@5": round(float(np.mean(vals["hits"])), 4),
            "MRR@5": round(float(np.mean(vals["rrs"])), 4),
        }

    ood_rejection_rate = (
        round(float(np.mean([1.0 if r["rejected"] else 0.0 for r in ood_results])), 4)
        if ood_results
        else 0.0
    )

    return {
        "retriever_metrics": summary_metrics,
        "ood_rejection_rate": ood_rejection_rate,
        "ood_details": ood_results,
        "per_question": detailed_rows,
    }


def plot_retrieval_comparison(
    retriever_metrics: Dict[str, Dict[str, float]],
    ablation_metrics: Optional[Dict[str, Dict[str, float]]] = None,
    output_path: Path = OUTPUTS_DIR / "retrieval_comparison.png",
) -> Path:
    """Genera e salva il grafico comparativo delle metriche di retrieval e ablazione chunking."""
    ensure_directories()
    sns.set_theme(style="whitegrid", context="notebook")

    ncols = 2 if ablation_metrics else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 5), dpi=150)
    if ncols == 1:
        axes = [axes]

    # Pannello 1: Dense vs Hybrid vs Hybrid + Rerank
    rows = []
    for mode, m in retriever_metrics.items():
        rows.append({"Strategia": mode, "Metrica": "Hit Rate@5", "Valore": m["HitRate@5"]})
        rows.append({"Strategia": mode, "Metrica": "MRR@5", "Valore": m["MRR@5"]})
    df1 = pd.DataFrame(rows)

    sns.barplot(data=df1, x="Strategia", y="Valore", hue="Metrica", palette=["#2563eb", "#10b981"], ax=axes[0])
    axes[0].set_ylim(0, 1.12)
    axes[0].set_title("Confronto Strategie di Retrieval (In-Domain)", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Punteggio")
    axes[0].tick_params(axis="x", rotation=12)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.3f", padding=3, fontsize=9, fontweight="bold")

    # Pannello 2: Ablazione Chunking (384/64 vs 768/128)
    if ablation_metrics:
        rows2 = []
        for cfg, m in ablation_metrics.items():
            rows2.append({"Chunking": cfg, "Metrica": "Hit Rate@5", "Valore": m["HitRate@5"]})
            rows2.append({"Chunking": cfg, "Metrica": "MRR@5", "Valore": m["MRR@5"]})
        df2 = pd.DataFrame(rows2)
        sns.barplot(data=df2, x="Chunking", y="Valore", hue="Metrica", palette=["#7c3aed", "#f59e0b"], ax=axes[1])
        axes[1].set_ylim(0, 1.12)
        axes[1].set_title("Ablazione Chunking (Hybrid + Rerank)", fontweight="bold")
        axes[1].set_xlabel("")
        axes[1].set_ylabel("Punteggio")
        for container in axes[1].containers:
            axes[1].bar_label(container, fmt="%.3f", padding=3, fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Salvato grafico comparativo in {output_path}")
    return output_path


def evaluate_no_rag_vs_rag(
    rag_chain: Any,
    base_llm: BaseChatModel,
    questions: List[str],
) -> List[Dict[str, str]]:
    """Confronta le risposte dell'LLM base (senza RAG) con la catena RAG su 3 domande specifiche."""
    comparisons = []
    for q in questions:
        no_rag_resp = base_llm.invoke(f"Rispondi in italiano in modo conciso: {q}")
        no_rag_text = no_rag_resp.content if hasattr(no_rag_resp, "content") else str(no_rag_resp)
        rag_out = rag_chain.invoke(q)
        comparisons.append(
            {
                "question": q,
                "no_rag_answer": no_rag_text.strip(),
                "rag_answer": rag_out["answer"],
                "rag_sources": rag_out["sources"],
            }
        )
    return comparisons


def evaluate_self_consistency(
    rag_chain: Any,
    embeddings: Any,
    paraphrase_pairs: List[Tuple[str, str]],
) -> List[Dict[str, Any]]:
    """Misura la stabilità delle risposte su domande riformulate tramite cosine similarity BGE-M3."""
    results = []
    for q1, q2 in paraphrase_pairs:
        a1 = rag_chain.invoke(q1)["answer"]
        a2 = rag_chain.invoke(q2)["answer"]
        vecs = np.array(embeddings.embed_documents([a1, a2]))
        sim = float(cosine_similarity([vecs[0]], [vecs[1]])[0][0])
        results.append(
            {
                "query_original": q1,
                "query_paraphrase": q2,
                "answer_1": a1,
                "answer_2": a2,
                "cosine_similarity": round(sim, 4),
            }
        )
    return results


def evaluate_with_ragas(
    rag_chain: Any,
    eval_df: pd.DataFrame,
    judge_llm: BaseChatModel,
    embeddings: Any,
    max_samples: int = 4,
) -> Dict[str, Any]:
    """
    Valuta un sottoinsieme rappresentativo tramite RAGAS 0.4.3 in modalità 100%
    reference-free (senza ground truth testuale):
      - Faithfulness (fedeltà della risposta al contesto)
      - ResponseRelevancy (pertinenza rispetto alla domanda)
      - LLMContextPrecisionWithoutReference (qualità/precisione dei contesti recuperati)
    """
    from datasets import Dataset
    from ragas import RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithoutReference,
        ResponseRelevancy,
    )

    subset = eval_df[eval_df["category"] != "out_of_domain"].head(max_samples)
    rows = {"user_input": [], "response": [], "retrieved_contexts": []}

    for _, r in subset.iterrows():
        out = rag_chain.invoke(r["question"])
        rows["user_input"].append(r["question"])
        rows["response"].append(out["answer"])
        rows["retrieved_contexts"].append(out["contexts"] or ["Nessun contesto"])

    ds = Dataset.from_dict(rows)
    wrapped_llm = LangchainLLMWrapper(judge_llm)
    wrapped_emb = LangchainEmbeddingsWrapper(embeddings)

    result = evaluate(
        dataset=ds,
        metrics=[
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithoutReference(),
        ],
        llm=wrapped_llm,
        embeddings=wrapped_emb,
        run_config=RunConfig(max_workers=1, timeout=180, max_retries=2),
    )
    df_res = result.to_pandas()

    def _safe_mean(col_candidates: List[str]) -> Optional[float]:
        for c in col_candidates:
            if c in df_res.columns:
                vals = pd.to_numeric(df_res[c], errors="coerce").dropna()
                if len(vals) > 0:
                    return round(float(vals.mean()), 4)
        return None

    return {
        "mode": "reference_free",
        "samples_evaluated": len(subset),
        "Faithfulness": _safe_mean(["faithfulness"]),
        "AnswerRelevancy": _safe_mean(["answer_relevancy", "response_relevancy"]),
        "ContextPrecisionWithoutReference": _safe_mean(
            ["llm_context_precision_without_reference", "context_precision"]
        ),
    }
