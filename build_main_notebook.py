"""Genera main_notebook.ipynb compatibile con esecuzione locale (Ollama/Hybrid) e Kaggle (OpenRouter)."""

from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}

cells = [
    nbf.v4.new_markdown_cell(
        """# RAG Multimodale su Paper Scientifici (arXiv)

Notebook end-to-end portabile (**PC Locale con Ollama/Hybrid** + **Kaggle con OpenRouter `:free`**) basato su **LangChain LCEL**, ricerca ibrida (**BAAI/bge-m3 + BM25 via RRF**), ricerca visiva cross-modale (**CLIP multilingue**), re-ranking (**Cross-Encoder**) e valutazione quantitativa (**Hit Rate@5, MRR@5, Ablazione Chunking, RAGAS 0.4.3 e Auto-Consistenza**)."""
    ),
    nbf.v4.new_code_cell(
        """# Su Kaggle (o al primo avvio) decommentare per installare le dipendenze:
# !pip install -q -r requirements.txt"""
    ),
    nbf.v4.new_markdown_cell("## 1. Configurazione Ambiente e Modelli (`src/config.py`)"),
    nbf.v4.new_code_cell(
        """import json
from pathlib import Path
from IPython.display import display, Image as IPyImage, Markdown
import pandas as pd

from src.config import (
    IS_KAGGLE, BASE_DIR, DEVICE, LLM_BACKEND,
    CHUNK_SIZE_MAIN, CHUNK_OVERLAP_MAIN, CHUNK_SIZE_ALT, CHUNK_OVERLAP_ALT,
    SIM_THRESHOLD, OUTPUTS_DIR, ensure_directories, get_models,
)

ensure_directories()
print(f"Ambiente : {'Kaggle' if IS_KAGGLE else 'Locale'}")
print(f"Device   : {DEVICE}")
print(f"Backend  : {LLM_BACKEND}")
print(f"Base dir : {BASE_DIR}")

gen_llm = vlm_llm = judge_llm = None
try:
    # Se LLM_BACKEND è "ollama" o "hybrid", get_models() installa automaticamente Ollama,
    # avvia `ollama serve` su localhost:11434 e scarica il modello (gemma3:4b / qwen2.5:7b) se mancante.
    gen_llm, vlm_llm, judge_llm = get_models(auto_setup_ollama=True)
    print("Modelli LLM/VLM/Judge caricati correttamente.")
except Exception as e:
    print(f"Attenzione: LLM non ancora configurato ({e}).")
    print("Imposta OPENROUTER_API_KEY oppure usa LLM_BACKEND='ollama' per eseguire 100% in locale.")"""
    ),
    nbf.v4.new_markdown_cell("## 2. Download Automatico degli 8 Paper arXiv (`src/download_papers.py`)"),
    nbf.v4.new_code_cell(
        """from src.download_papers import download_all_papers

pdf_paths = download_all_papers()"""
    ),
    nbf.v4.new_markdown_cell("## 3. Estrazione Multimodale: Testo Gerarchico + Figure (`src/pdf_extractor.py`)"),
    nbf.v4.new_code_cell(
        """from src.pdf_extractor import extract_all_pdfs

extraction = extract_all_pdfs()
print(f"Sezioni estratte: {len(extraction.sections)} | Figure PNG estratte: {len(extraction.figures)}")
if extraction.figures:
    f0 = extraction.figures[0]
    print(f"Esempio figura: {f0.figure_id} ({f0.paper_title}, pag. {f0.page_num})")
    print(f"Didascalia: {f0.caption[:200]}")
    display(IPyImage(filename=f0.image_path, width=480))"""
    ),
    nbf.v4.new_markdown_cell("## 4. Descrizione Figure tramite VLM con Cache JSON e Budget Guard (`src/vision_captioner.py`)"),
    nbf.v4.new_code_cell(
        """from src.vision_captioner import describe_figures_with_vlm

figure_descriptions = describe_figures_with_vlm(extraction.figures, vlm_llm=vlm_llm)"""
    ),
    nbf.v4.new_markdown_cell("## 5. Chunking Token-Aware, Doppio Indice Chroma (BGE-M3 + CLIP) e BM25 (`src/indexing.py`)"),
    nbf.v4.new_code_cell(
        """from src.indexing import (
    get_text_embeddings,
    build_text_and_figure_documents,
    build_text_chroma_and_bm25,
    build_image_chroma_index,
)
from src.retriever import HybridMultimodalRetriever

embeddings = get_text_embeddings()

docs_384 = build_text_and_figure_documents(
    extraction.sections, extraction.figures, figure_descriptions,
    chunk_size=CHUNK_SIZE_MAIN, chunk_overlap=CHUNK_OVERLAP_MAIN,
)
vs_384, bm25_384, docs_384 = build_text_chroma_and_bm25(
    docs_384, embeddings, collection_name="rag_text_index", reset=True
)
img_collection = build_image_chroma_index(
    extraction.figures, collection_name="rag_image_index", reset=True
)

retriever = HybridMultimodalRetriever(
    vectorstore=vs_384,
    bm25=bm25_384,
    documents=docs_384,
    image_collection=img_collection,
    load_reranker=True,
    load_clip_text=True,
)"""
    ),
    nbf.v4.new_markdown_cell("## 6. Test Interattivo della Catena RAG LCEL con Citazioni e Figure (`src/rag_chain.py`)"),
    nbf.v4.new_code_cell(
        """from src.rag_chain import build_rag_chain

test_queries = [
    "Quali sono le principali differenze tra Self-RAG e CRAG nel correggere un retrieval imperfetto?",
    "Cosa mostra la curva a U nel paper Lost in the Middle?",
    "Qual è la ricetta tradizionale della pasta alla carbonara romana?",
]

if gen_llm is not None:
    rag_chain = build_rag_chain(retriever, gen_llm, sim_threshold=SIM_THRESHOLD)
    for q in test_queries:
        res = rag_chain.invoke(q)
        display(Markdown(f"### Domanda: {q}\\n\\n{res['answer']}"))
        if res["sources"]:
            display(Markdown("**Fonti citate:**\\n" + "\\n".join(f"- {s}" for s in res["sources"])))
        for fig in res["retrieved_figures"]:
            print(f"[Figura CLIP score={fig['clip_score']}] {fig['paper_title']} (pag. {fig['page_num']})")
            display(IPyImage(filename=fig["image_path"], width=420))
else:
    for q in test_queries:
        ret = retriever.retrieve_and_rerank(q, sim_threshold=SIM_THRESHOLD)
        print(f"\\nQuery: {q}")
        print(f"  Max Cross-Encoder Score: {ret.max_score} | Sotto soglia (OOD): {ret.below_threshold}")
        for i, (d, s) in enumerate(zip(ret.documents[:3], ret.scores[:3]), 1):
            print(f"  [{i}] ({s:.3f}) {d.metadata['source_file']} pag.{d.metadata['page_num']} — {d.metadata['section_path']}")"""
    ),
    nbf.v4.new_markdown_cell("## 7. Valutazione Quantitativa: Retriever, Ablazione Chunking e Grafici (`src/evaluation.py`)"),
    nbf.v4.new_code_cell(
        """from src.evaluation import (
    save_eval_questions,
    evaluate_retriever_modes,
    plot_retrieval_comparison,
)

eval_df = save_eval_questions()
display(eval_df[["id", "category", "question", "expected_papers"]])

eval_main = evaluate_retriever_modes(retriever, eval_df, k=5, sim_threshold=SIM_THRESHOLD)
display(pd.DataFrame(eval_main["retriever_metrics"]).T)
print(f"Out-of-Domain Rejection Rate: {eval_main['ood_rejection_rate'] * 100:.1f}%")

# Ablazione Chunking: 768 token / 128 overlap
docs_768 = build_text_and_figure_documents(
    extraction.sections, extraction.figures, figure_descriptions,
    chunk_size=CHUNK_SIZE_ALT, chunk_overlap=CHUNK_OVERLAP_ALT,
)
vs_768, bm25_768, docs_768 = build_text_chroma_and_bm25(
    docs_768, embeddings, collection_name="rag_text_index_768", reset=True
)
retriever_768 = HybridMultimodalRetriever(
    vectorstore=vs_768, bm25=bm25_768, documents=docs_768,
    image_collection=None, load_reranker=False, load_clip_text=False,
)
retriever_768.reranker = retriever.reranker
eval_768 = evaluate_retriever_modes(retriever_768, eval_df, k=5, sim_threshold=SIM_THRESHOLD)

ablation_metrics = {
    "384 tok / 64 ovl": eval_main["retriever_metrics"]["Hybrid + Rerank (Cross-Encoder)"],
    "768 tok / 128 ovl": eval_768["retriever_metrics"]["Hybrid + Rerank (Cross-Encoder)"],
}
display(pd.DataFrame(ablation_metrics).T)

plot_path = plot_retrieval_comparison(eval_main["retriever_metrics"], ablation_metrics)
display(IPyImage(filename=str(plot_path), width=850))"""
    ),
    nbf.v4.new_markdown_cell("## 8. Confronto No-RAG vs RAG, RAGAS 0.4.3 e Auto-Consistenza"),
    nbf.v4.new_code_cell(
        """from src.evaluation import evaluate_no_rag_vs_rag, evaluate_self_consistency, evaluate_with_ragas

if gen_llm is not None:
    rag_chain = build_rag_chain(retriever, gen_llm, sim_threshold=SIM_THRESHOLD)

    no_rag_cmp = evaluate_no_rag_vs_rag(
        rag_chain, gen_llm,
        [
            "Quali sono i quattro reflection tokens di Self-RAG?",
            "Quali sono le tre azioni correttive del retrieval evaluator in CRAG?",
            "Come decide FLARE quando attivare un nuovo recupero durante la generazione?",
        ],
    )
    for item in no_rag_cmp:
        display(Markdown(
            f"#### {item['question']}\\n"
            f"- **Senza RAG:** {item['no_rag_answer']}\\n\\n"
            f"- **Con RAG:** {item['rag_answer']}"
        ))

    sc_res = evaluate_self_consistency(
        rag_chain, embeddings,
        [
            ("Qual è la differenza tra RAG-Sequence e RAG-Token?",
             "In che modo RAG-Token differisce da RAG-Sequence nel paper di Lewis et al.?"),
            ("Cosa descrive il fenomeno Lost in the Middle?",
             "Come varia l'accuratezza degli LLM al variare della posizione del documento nel contesto lungo?"),
            ("Come funziona il retrieval evaluator di CRAG?",
             "Quali azioni intraprende Corrective RAG quando i documenti recuperati sono errati o ambigui?"),
        ],
    )
    display(pd.DataFrame(sc_res)[["query_original", "query_paraphrase", "cosine_similarity"]])

    if judge_llm is not None:
        ragas_scores = evaluate_with_ragas(rag_chain, eval_df, judge_llm=judge_llm, embeddings=embeddings, max_samples=6)
        print("Metriche RAGAS (0.4.3):", ragas_scores)
else:
    print("Configura Ollama o OPENROUTER_API_KEY per eseguire No-RAG vs RAG, RAGAS e Auto-Consistenza.")"""
    ),
    nbf.v4.new_markdown_cell(
        """## 9. Analisi Qualitativa degli Errori (Error Analysis)

Dall'ispezione delle metriche per domanda (`eval_main["per_question"]`) emergono due tipologie tipiche di criticità nei sistemi RAG multimodali:

1. **Query di sintesi multi-paper (es. confronto Self-RAG vs CRAG o DPR vs BM25):** quando una domanda richiede contemporaneamente evidenze da due paper distinti, il Cross-Encoder può concentrare i top-5 chunk su un solo documento (quello con maggiore densità terminologica della query), riducendo la copertura del secondo paper. In produzione questo si mitiga applicando *Maximal Marginal Relevance (MMR)* o imponendo un limite massimo di chunk per singolo `source_file`.
2. **Query visive su grafici privi di testo esplicito nella didascalia:** la ricerca cross-modale CLIP (`clip-ViT-B-32-multilingual-v1`) cattura bene la struttura visiva generale (curve, diagrammi a blocchi), ma fatica a leggere etichette numeriche piccole sugli assi. L'integrazione delle descrizioni generate dal VLM (`outputs/figure_descriptions.json`) nell'indice testuale `BAAI/bge-m3` compensa questo limite rendendo ricercabili anche i dettagli testuali dei grafici."""
    ),
]

nb["cells"] = cells
out_path = Path(__file__).resolve().parent / "main_notebook.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook creato: {out_path}")
