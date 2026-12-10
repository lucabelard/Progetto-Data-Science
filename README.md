# RAG Multimodale su Paper Scientifici (arXiv)

Sistema **Retrieval-Augmented Generation (RAG) Multimodale** completo, riproducibile e portabile (**PC Locale + Kaggle**), basato su **LangChain (LCEL)**, ricerca ibrida (**BAAI/bge-m3 + BM25 via RRF**), ricerca visiva cross-modale (**CLIP**), re-ranking (**Cross-Encoder**) e valutazione quantitativa (**Hit Rate@5, MRR@5, Ablazione Chunking, RAGAS 0.4.3, Auto-Consistenza**).

## Struttura del Progetto
- `src/config.py`: rilevamento automatico Locale/Kaggle, hardware (`cuda`/`cpu`) e switch tra backend `"ollama"`, `"openrouter"` e `"hybrid"`.
- `src/download_papers.py`: download automatico degli 8 paper fondamentali da arXiv in `data/pdf/`.
- `src/pdf_extractor.py`: estrazione gerarchica del testo (`section_path`) e delle figure raster/vettoriali (`150 DPI` PNG + didascalie).
- `src/vision_captioner.py`: descrizione tecnica delle figure via VLM con cache persistente (`outputs/figure_descriptions.json`) e budget guard giornaliero (`MAX_DAILY_VLM_CALLS = 35`).
- `src/indexing.py`: chunking token-aware (`BAAI/bge-m3`, `384/64` e `768/128`), doppio indice Chroma persistente (`rag_text_index` + `rag_image_index`) e `BM25`.
- `src/retriever.py`: recall ibrido (Dense + BM25 via RRF), CLIP cross-modale (`MIN_CLIP_SCORE = 0.20`), re-ranking Cross-Encoder (`mmarco-mMiniLMv2-L12-H384-v1`) e filtro anti-allucinazione (`SIM_THRESHOLD`).
- `src/rag_chain.py`: catena LCEL con system prompt rigoroso in italiano e citazioni numeriche `[1]`, `[2]`.
- `src/evaluation.py`: 20 domande di valutazione (`outputs/eval_questions.csv`), Hit Rate@5, MRR@5, ablazione chunking, grafico comparativo (`outputs/retrieval_comparison.png`), No-RAG vs RAG, RAGAS 0.4.3 e Auto-Consistenza.
- `main_notebook.ipynb`: notebook principale eseguibile end-to-end (Locale + Kaggle).
- `run_pipeline.py`: script eseguibile da riga di comando.

## Avvio Rapido
```powershell
# Locale (Python 3.11)
.\.venv_rag\Scripts\Activate.ps1
# Opzionale: imposta OPENROUTER_API_KEY in .env oppure avvia Ollama con qwen2.5:7b
python run_pipeline.py
```
