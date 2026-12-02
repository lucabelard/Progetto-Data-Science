# Sentiment Analysis su IMDB 50K Movie Reviews (NLP)

Progetto universitario di **Natural Language Processing (NLP)** per la classificazione binaria del sentiment sul dataset **IMDB Dataset of 50K Movie Reviews**, confrontando **FastText (supervisionato con bigrammi)** e **Word2Vec (Skip-gram) + Rete Neurale Conv1D-BiLSTM**.

## Struttura del Progetto
- `Sentiment_Analysis_IMDB_50K.ipynb`: Notebook completo e commentato, compatibile con **Google Colab** e **Jupyter**.
- `sentiment_analysis_imdb.py`: Script Python modulare ed eseguibile end-to-end (Steps 1–7).
- `download_imdb.py`: Scarica automaticamente le 50.000 recensioni IMDB da HuggingFace (`stanfordnlp/imdb`) in formato `IMDB Dataset.csv`.
- `output_plots/`: Tutti i grafici ad alta risoluzione (`300 DPI`) e i file di riepilogo (`models_comparison.csv`, `error_analysis.csv`, `results_summary.json`).
- `requirements.txt`: Dipendenze Python.

## Esecuzione Locale
```powershell
.\.venv\Scripts\Activate.ps1
python download_imdb.py
python sentiment_analysis_imdb.py
```
