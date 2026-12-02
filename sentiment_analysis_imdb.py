"""
Progetto Data Science: Sentiment Analysis su IMDB 50K Movie Reviews
Pipeline completa end-to-end:
  - Step 1: Caricamento ed Exploratory Data Analysis (EDA)
  - Step 2: Pre-processing Avanzato del Testo
  - Step 3: Analisi Lessicale e Visiva (WordCloud & TextBlob)
  - Step 4: Suddivisione Stratificata Train / Test (80/20)
  - Step 5: Approccio 1 — Classificazione con FastText (supervisionato, bigrammi)
  - Step 6: Approccio 2 — Word2Vec (Skip-gram) + Rete Neurale Conv1D-BiLSTM
  - Step 7: Confronto Finale dei Modelli e Error Analysis

Compatibile con esecuzione locale e Google Colab / Jupyter.
"""

import html
import json
import os
import random
import re
import string
import time
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")

# Impostazione riproducibilità
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)

import numpy as np

np.random.seed(SEED)

import pandas as pd
import matplotlib

# Usa backend non-interattivo se eseguito come script da terminale
if not hasattr(matplotlib, "get_backend") or matplotlib.get_backend().lower() != "module://matplotlib_inline.backend_inline":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

from bs4 import BeautifulSoup
import contractions
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob

import fasttext
from gensim.models import Word2Vec
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

import tensorflow as tf

tf.random.set_seed(SEED)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    Bidirectional,
    Conv1D,
    Dense,
    Dropout,
    Embedding,
    LSTM,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

# Stile grafici uniforme e leggibile per relazione
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
    }
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "IMDB Dataset.csv"
PLOTS_DIR = BASE_DIR / "output_plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def download_nltk_resources() -> None:
    """Scarica silenziosamente le risorse NLTK necessarie."""
    for res in ("stopwords", "punkt", "punkt_tab", "wordnet", "omw-1.4"):
        try:
            nltk.download(res, quiet=True)
        except Exception:
            pass


def build_stopwords_preserving_negations() -> set:
    """
    Costruisce il set di stop words inglesi preservando le negazioni chiave
    fondamentali per il sentiment (es. 'not', 'no', 'never', 'nor', 'neither').
    """
    stop_words = set(stopwords.words("english"))
    negations_to_keep = {
        "no",
        "not",
        "nor",
        "neither",
        "never",
        "none",
        "nothing",
        "nowhere",
        "hardly",
        "barely",
        "scarcely",
        "cannot",
        "against",
        "without",
    }
    stop_words -= negations_to_keep
    return stop_words


# Regex precompilate per velocità
HTML_TAG_RE = re.compile(r"<.*?>")
URL_RE = re.compile(r"http\S+|www\S+")
MENTION_RE = re.compile(r"@\w+")
REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
MULTISPACE_RE = re.compile(r"\s+")


def make_clean_text_fn(stop_words: set, lemmatizer: WordNetLemmatizer):
    """Restituisce la funzione modulare clean_text(text) con cache sul lemmatizzatore."""
    lemma_cache = {}

    def lemmatize_cached(token: str) -> str:
        res = lemma_cache.get(token)
        if res is None:
            res = lemmatizer.lemmatize(token)
            lemma_cache[token] = res
        return res

    def clean_text(text: str) -> str:
        if not isinstance(text, str):
            return ""
        # 1. Rimozione markup HTML (BeautifulSoup su tag presenti + unescape entità HTML)
        if "<" in text and ">" in text:
            text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
        text = html.unescape(HTML_TAG_RE.sub(" ", text))

        # 2. Rimozione URL e menzioni
        text = URL_RE.sub(" ", text)
        text = MENTION_RE.sub(" ", text)

        # 3. Espansione contrazioni inglesi (prima di rimuovere la punteggiatura)
        text = contractions.fix(text)

        # 4. Lowercasing
        text = text.lower()

        # 5. Normalizzazione caratteri ripetuti (es. goooood -> good)
        text = REPEAT_CHAR_RE.sub(r"\1\1", text)

        # 6. Rimozione punteggiatura e numeri (solo lettere e spazi)
        text = NON_ALPHA_RE.sub(" ", text)
        text = MULTISPACE_RE.sub(" ", text).strip()

        # 7 & 8. Tokenizzazione, rimozione stopwords (preservando negazioni) e lemmatizzazione
        tokens = [
            lemmatize_cached(tok)
            for tok in text.split()
            if tok not in stop_words and len(tok) > 1
        ]
        return " ".join(tokens)

    return clean_text


def save_fig(filename: str) -> Path:
    path = PLOTS_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [PLOT] Salvato: {path}")
    return path


def main() -> None:
    t0 = time.time()
    summary = {}

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"File '{DATA_PATH}' non trovato. Esegui prima: python download_imdb.py"
        )

    download_nltk_resources()

    # =========================================================================
    # STEP 1: CARICAMENTO ED EXPLORATORY DATA ANALYSIS (EDA)
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 1: Caricamento ed Exploratory Data Analysis (EDA)")
    print("=" * 70)

    df = pd.read_csv(DATA_PATH, encoding="utf-8")
    initial_shape = df.shape
    null_counts = df.isnull().sum().to_dict()
    dup_count = int(df.duplicated().sum())

    print(f"Shape iniziale: {initial_shape}")
    print("\nInfo dataset:")
    df.info()
    print("\nPrimi 5 record:")
    print(df.head())
    print(f"\nValori nulli per colonna: {null_counts}")
    print(f"Record duplicati rilevati: {dup_count}")

    # Pulizia strutturale
    df.dropna(subset=["review", "sentiment"], inplace=True)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"Shape dopo pulizia strutturale (rimozione nulli/duplicati): {df.shape}")

    class_counts = df["sentiment"].value_counts()
    print("\nDistribuzione classi target:")
    print(class_counts)

    summary["eda"] = {
        "initial_rows": int(initial_shape[0]),
        "initial_cols": int(initial_shape[1]),
        "null_counts": {k: int(v) for k, v in null_counts.items()},
        "duplicates_removed": dup_count,
        "clean_rows": int(len(df)),
        "class_counts": {k: int(v) for k, v in class_counts.items()},
    }

    # Plot 1: Bilanciamento classi
    fig, ax = plt.subplots(figsize=(7, 5))
    palette = {"positive": "#2ecc71", "negative": "#e74c3c"}
    sns.countplot(
        data=df,
        x="sentiment",
        order=["positive", "negative"],
        palette=palette,
        ax=ax,
    )
    ax.set_title("Distribuzione delle Classi Target (IMDB 50K)")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Numero di Recensioni")
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=4, fontweight="bold")
    save_fig("01_class_balance.png")

    # Analisi lunghezza recensioni
    df["char_count"] = df["review"].str.len()
    df["word_count"] = df["review"].str.split().str.len()

    len_stats = df.groupby("sentiment")[["char_count", "word_count"]].describe()
    print("\nStatistiche descrittive lunghezza recensioni per sentiment:")
    print(len_stats)

    summary["eda"]["word_count_stats"] = {
        sent: {
            "mean": round(float(df.loc[df["sentiment"] == sent, "word_count"].mean()), 2),
            "median": round(float(df.loc[df["sentiment"] == sent, "word_count"].median()), 2),
            "p90": round(float(df.loc[df["sentiment"] == sent, "word_count"].quantile(0.90)), 2),
            "max": int(df.loc[df["sentiment"] == sent, "word_count"].max()),
        }
        for sent in ("positive", "negative")
    }

    # Plot 2: Istogramma/KDE + Boxplot lunghezza parole
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(
        data=df[df["word_count"] <= 1000],
        x="word_count",
        hue="sentiment",
        kde=True,
        bins=50,
        palette=palette,
        alpha=0.45,
        ax=axes[0],
    )
    axes[0].axvline(250, color="#1f2937", linestyle="--", linewidth=1.4, label="maxlen = 250")
    axes[0].set_title("Distribuzione Lunghezza Recensioni (<= 1000 parole)")
    axes[0].set_xlabel("Numero di Parole")
    axes[0].set_ylabel("Frequenza")
    axes[0].legend(title="Sentiment")

    sns.boxplot(
        data=df,
        x="sentiment",
        y="word_count",
        order=["positive", "negative"],
        palette=palette,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_title("Boxplot Lunghezza Parole per Sentiment (senza outlier estremi)")
    axes[1].set_xlabel("Sentiment")
    axes[1].set_ylabel("Numero di Parole")
    save_fig("02_review_length_distribution.png")

    # =========================================================================
    # STEP 2: PRE-PROCESSING AVANZATO DEL TESTO
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 2: Pre-processing Avanzato del Testo")
    print("=" * 70)

    t_clean = time.time()
    stop_words = build_stopwords_preserving_negations()
    lemmatizer = WordNetLemmatizer()
    clean_text = make_clean_text_fn(stop_words, lemmatizer)

    df["cleaned_review"] = df["review"].apply(clean_text)
    print(f"Pre-processing completato su {len(df)} recensioni in {time.time() - t_clean:.1f}s.")

    # Rimuove eventuali recensioni diventate vuote dopo la pulizia
    df = df[df["cleaned_review"].str.len() > 0].reset_index(drop=True)

    print("\nConfronto visivo (3 esempi Originale vs Pulito):")
    examples = []
    for idx in range(3):
        orig = df.loc[idx, "review"]
        clean = df.loc[idx, "cleaned_review"]
        sent = df.loc[idx, "sentiment"]
        print(f"\n--- Esempio {idx + 1} [{sent}] ---")
        print(f"ORIGINALE: {orig[:280]}...")
        print(f"PULITO   : {clean[:280]}...")
        examples.append({"sentiment": sent, "original": orig[:300], "cleaned": clean[:300]})
    summary["preprocessing_examples"] = examples

    # =========================================================================
    # STEP 3: ANALISI LESSICALE E VISIVA (WORDCLOUD & TEXTBLOB)
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 3: Analisi Lessicale e Visiva (WordCloud & TextBlob)")
    print("=" * 70)

    # Frequenze parole per classe e generale (molto più efficiente in RAM per WordCloud)
    pos_tokens = Counter()
    neg_tokens = Counter()
    for text, sent in zip(df["cleaned_review"], df["sentiment"]):
        toks = text.split()
        if sent == "positive":
            pos_tokens.update(toks)
        else:
            neg_tokens.update(toks)
    all_tokens = pos_tokens + neg_tokens

    # Plot 3: WordCloud generale
    wc_all = WordCloud(
        width=1200,
        height=600,
        background_color="white",
        colormap="viridis",
        max_words=150,
        random_state=SEED,
    ).generate_from_frequencies(all_tokens)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc_all, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("WordCloud Generale — Corpus IMDB Pulito")
    save_fig("03_wordcloud_general.png")

    # Plot 4: WordCloud comparative (Positive vs Negative)
    wc_pos = WordCloud(
        width=800,
        height=500,
        background_color="white",
        colormap="YlGnBu",
        max_words=120,
        random_state=SEED,
    ).generate_from_frequencies(pos_tokens)

    wc_neg = WordCloud(
        width=800,
        height=500,
        background_color="white",
        colormap="OrRd",
        max_words=120,
        random_state=SEED,
    ).generate_from_frequencies(neg_tokens)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].imshow(wc_pos, interpolation="bilinear")
    axes[0].axis("off")
    axes[0].set_title("WordCloud — Recensioni Positive")

    axes[1].imshow(wc_neg, interpolation="bilinear")
    axes[1].axis("off")
    axes[1].set_title("WordCloud — Recensioni Negative")
    save_fig("04_wordcloud_comparative.png")

    # Plot 5: Top 20 parole più frequenti per classe
    top20_pos = pos_tokens.most_common(20)
    top20_neg = neg_tokens.most_common(20)
    summary["top20_words"] = {
        "positive": top20_pos,
        "negative": top20_neg,
    }

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    pos_df = pd.DataFrame(top20_pos, columns=["word", "count"]).iloc[::-1]
    neg_df = pd.DataFrame(top20_neg, columns=["word", "count"]).iloc[::-1]

    axes[0].barh(pos_df["word"], pos_df["count"], color="#2ecc71", edgecolor="#1e8449")
    axes[0].set_title("Top 20 Parole — Recensioni Positive")
    axes[0].set_xlabel("Frequenza")

    axes[1].barh(neg_df["word"], neg_df["count"], color="#e74c3c", edgecolor="#922b21")
    axes[1].set_title("Top 20 Parole — Recensioni Negative")
    axes[1].set_xlabel("Frequenza")
    save_fig("05_top20_words_per_class.png")

    # Analisi lessicale con TextBlob (campione stratificato di 10.000 recensioni per bilanciare precisione e velocità)
    tb_sample = (
        df.groupby("sentiment", group_keys=False)
        .apply(lambda g: g.sample(n=min(5000, len(g)), random_state=SEED))
        .reset_index(drop=True)
    )
    tb_pol = []
    tb_sub = []
    for txt in tb_sample["cleaned_review"]:
        blob = TextBlob(txt)
        tb_pol.append(blob.sentiment.polarity)
        tb_sub.append(blob.sentiment.subjectivity)

    tb_sample["polarity"] = tb_pol
    tb_sample["subjectivity"] = tb_sub

    tb_stats = tb_sample.groupby("sentiment")[["polarity", "subjectivity"]].agg(["mean", "median", "std"])
    print("\nStatistiche TextBlob (campione stratificato 10.000 recensioni):")
    print(tb_stats)
    summary["textblob"] = {
        sent: {
            "polarity_mean": round(float(tb_sample.loc[tb_sample["sentiment"] == sent, "polarity"].mean()), 4),
            "subjectivity_mean": round(float(tb_sample.loc[tb_sample["sentiment"] == sent, "subjectivity"].mean()), 4),
        }
        for sent in ("positive", "negative")
    }

    # Plot 6: Scatter Plot + Boxplot TextBlob
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.scatterplot(
        data=tb_sample.sample(n=2500, random_state=SEED),
        x="polarity",
        y="subjectivity",
        hue="sentiment",
        palette=palette,
        alpha=0.4,
        s=22,
        ax=axes[0],
    )
    axes[0].axvline(0.0, color="#1f2937", linestyle="--", linewidth=1.2)
    axes[0].set_title("TextBlob: Polarità vs Soggettività (campione 2.500)")
    axes[0].set_xlabel("Polarity (-1 = Negativa, +1 = Positiva)")
    axes[0].set_ylabel("Subjectivity (0 = Oggettiva, 1 = Soggettiva)")

    sns.boxplot(
        data=tb_sample,
        x="sentiment",
        y="polarity",
        order=["positive", "negative"],
        palette=palette,
        ax=axes[1],
    )
    axes[1].axhline(0.0, color="#1f2937", linestyle="--", linewidth=1.2)
    axes[1].set_title("Distribuzione Polarità TextBlob per Classe Reale")
    axes[1].set_xlabel("Sentiment Reale")
    axes[1].set_ylabel("Polarity TextBlob")
    save_fig("06_textblob_polarity_subjectivity.png")

    # =========================================================================
    # STEP 4: SUDDIVISIONE TRAIN / TEST SET (80/20 STRATIFICATO)
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 4: Suddivisione Train / Test Set (80/20 stratificato)")
    print("=" * 70)

    df["label"] = (df["sentiment"] == "positive").astype(int)
    X_train, X_test, y_train, y_test, raw_train, raw_test = train_test_split(
        df["cleaned_review"].values,
        df["label"].values,
        df["review"].values,
        test_size=0.20,
        stratify=df["label"].values,
        random_state=SEED,
    )
    print(f"Training Set: {len(X_train)} campioni (positivi: {y_train.sum()}, negativi: {(1 - y_train).sum()})")
    print(f"Test Set    : {len(X_test)} campioni (positivi: {y_test.sum()}, negativi: {(1 - y_test).sum()})")

    # =========================================================================
    # STEP 5: APPROCCIO 1 — CLASSIFICAZIONE CON FASTTEXT
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 5: Approccio 1 — Classificazione con FastText")
    print("=" * 70)

    train_ft_path = BASE_DIR / "train.ft.txt"
    test_ft_path = BASE_DIR / "test.ft.txt"

    with open(train_ft_path, "w", encoding="utf-8") as f:
        for text, lbl in zip(X_train, y_train):
            f.write(f"__label__{lbl} {text}\n")

    with open(test_ft_path, "w", encoding="utf-8") as f:
        for text, lbl in zip(X_test, y_test):
            f.write(f"__label__{lbl} {text}\n")

    t_ft = time.time()
    ft_model = fasttext.train_supervised(
        input=str(train_ft_path),
        lr=0.5,
        epoch=25,
        wordNgrams=2,
        dim=100,
        loss="softmax",
        verbose=0,
    )
    print(f"Addestramento FastText completato in {time.time() - t_ft:.1f}s.")

    ft_preds = []
    ft_probs = []
    for text in X_test:
        labels, probs = ft_model.predict(text, k=2)
        pred_lbl = int(labels[0].replace("__label__", ""))
        ft_preds.append(pred_lbl)
        # Probabilità della classe positiva (1)
        prob_pos = float(probs[0]) if pred_lbl == 1 else float(1.0 - probs[0])
        ft_probs.append(prob_pos)

    ft_preds = np.array(ft_preds)
    ft_probs = np.array(ft_probs)

    ft_acc = accuracy_score(y_test, ft_preds)
    ft_prec, ft_rec, ft_f1, _ = precision_recall_fscore_support(
        y_test, ft_preds, average="binary"
    )
    print("\nClassification Report — FastText:")
    print(classification_report(y_test, ft_preds, target_names=["Negative (0)", "Positive (1)"], digits=4))

    cm_ft = confusion_matrix(y_test, ft_preds)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm_ft,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative (0)", "Positive (1)"],
        yticklabels=["Negative (0)", "Positive (1)"],
        cbar=False,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Matrice di Confusione — FastText (Acc: {ft_acc:.4f})")
    ax.set_xlabel("Classe Predetta")
    ax.set_ylabel("Classe Reale")
    save_fig("07_confusion_matrix_fasttext.png")

    # =========================================================================
    # STEP 6: APPROCCIO 2 — WORD2VEC + RETE NEURALE (Conv1D-BiLSTM)
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 6: Approccio 2 — Word2Vec + Rete Neurale (Conv1D-BiLSTM)")
    print("=" * 70)

    t_w2v = time.time()
    tokenized_train = [txt.split() for txt in X_train]
    w2v_model = Word2Vec(
        sentences=tokenized_train,
        vector_size=100,
        window=5,
        min_count=2,
        workers=4,
        sg=1,
        seed=SEED,
        epochs=5,
    )
    print(f"Addestramento Word2Vec (Skip-gram) completato in {time.time() - t_w2v:.1f}s.")

    sanity_terms = ["movie", "boring", "masterpiece"]
    sanity_results = {}
    print("\nSanity Check Word2Vec (top 5 parole più simili):")
    for term in sanity_terms:
        if term in w2v_model.wv:
            sims = [(w, round(float(s), 4)) for w, s in w2v_model.wv.most_similar(term, topn=5)]
            sanity_results[term] = sims
            print(f"  '{term}' -> {sims}")
    summary["word2vec_sanity_check"] = sanity_results

    # Tokenizzazione Keras (fittata SOLO sul Training Set) e Padding
    MAX_VOCAB = 20000
    MAX_LEN = 250
    EMBEDDING_DIM = 100

    tokenizer = Tokenizer(num_words=MAX_VOCAB, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train)

    X_train_seq = pad_sequences(
        tokenizer.texts_to_sequences(X_train), maxlen=MAX_LEN, padding="post", truncating="post"
    )
    X_test_seq = pad_sequences(
        tokenizer.texts_to_sequences(X_test), maxlen=MAX_LEN, padding="post", truncating="post"
    )

    vocab_size = min(MAX_VOCAB, len(tokenizer.word_index) + 1)
    embedding_matrix = np.zeros((vocab_size, EMBEDDING_DIM), dtype=np.float32)
    hits = 0
    for word, idx in tokenizer.word_index.items():
        if idx >= vocab_size:
            continue
        if word in w2v_model.wv:
            embedding_matrix[idx] = w2v_model.wv[word]
            hits += 1
    print(f"Embedding Matrix costruita: shape={embedding_matrix.shape}, copertura Word2Vec={hits}/{vocab_size - 1} ({hits / (vocab_size - 1) * 100:.1f}%)")

    # Architettura Conv1D + Bidirectional LSTM
    dl_model = Sequential(
        [
            Embedding(
                input_dim=vocab_size,
                output_dim=EMBEDDING_DIM,
                weights=[embedding_matrix],
                input_length=MAX_LEN,
                trainable=True,
            ),
            Conv1D(filters=128, kernel_size=5, activation="relu"),
            Bidirectional(LSTM(64, return_sequences=False)),
            Dropout(0.5),
            Dense(32, activation="relu"),
            Dropout(0.3),
            Dense(1, activation="sigmoid"),
        ]
    )
    dl_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    dl_model.summary()

    early_stop = EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True, verbose=1
    )

    t_dl = time.time()
    history = dl_model.fit(
        X_train_seq,
        y_train,
        validation_split=0.15,
        batch_size=128,
        epochs=10,
        callbacks=[early_stop],
        verbose=1,
    )
    print(f"Addestramento Conv1D-BiLSTM completato in {time.time() - t_dl:.1f}s.")

    # Plot 8: Curve di Apprendimento (Loss e Accuracy)
    hist_df = pd.DataFrame(history.history)
    epochs_range = range(1, len(hist_df) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs_range, hist_df["loss"], "o-", label="Training Loss", linewidth=2)
    axes[0].plot(epochs_range, hist_df["val_loss"], "s--", label="Validation Loss", linewidth=2)
    axes[0].set_title("Curve di Apprendimento — Loss")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("Binary Cross-Entropy Loss")
    axes[0].legend()

    axes[1].plot(epochs_range, hist_df["accuracy"], "o-", label="Training Accuracy", linewidth=2)
    axes[1].plot(epochs_range, hist_df["val_accuracy"], "s--", label="Validation Accuracy", linewidth=2)
    axes[1].set_title("Curve di Apprendimento — Accuracy")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    save_fig("08_dl_learning_curves.png")

    # Valutazione sul Test Set
    dl_probs = dl_model.predict(X_test_seq, batch_size=256, verbose=0).ravel()
    dl_preds = (dl_probs >= 0.5).astype(int)

    dl_acc = accuracy_score(y_test, dl_preds)
    dl_prec, dl_rec, dl_f1, _ = precision_recall_fscore_support(
        y_test, dl_preds, average="binary"
    )
    print("\nClassification Report — Word2Vec + Conv1D-BiLSTM:")
    print(classification_report(y_test, dl_preds, target_names=["Negative (0)", "Positive (1)"], digits=4))

    cm_dl = confusion_matrix(y_test, dl_preds)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm_dl,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=["Negative (0)", "Positive (1)"],
        yticklabels=["Negative (0)", "Positive (1)"],
        cbar=False,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Matrice di Confusione — Word2Vec + Conv1D-BiLSTM (Acc: {dl_acc:.4f})")
    ax.set_xlabel("Classe Predetta")
    ax.set_ylabel("Classe Reale")
    save_fig("09_confusion_matrix_w2v_bilstm.png")

    # =========================================================================
    # STEP 7: CONFRONTO FINALE DEI MODELLI E ERROR ANALYSIS
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 7: Confronto Finale dei Modelli e Error Analysis")
    print("=" * 70)

    comparison_df = pd.DataFrame(
        [
            {
                "Modello": "FastText (Supervised, wordNgrams=2)",
                "Accuracy": round(float(ft_acc), 4),
                "Precision": round(float(ft_prec), 4),
                "Recall": round(float(ft_rec), 4),
                "F1-Score": round(float(ft_f1), 4),
            },
            {
                "Modello": "Word2Vec + Conv1D-BiLSTM",
                "Accuracy": round(float(dl_acc), 4),
                "Precision": round(float(dl_prec), 4),
                "Recall": round(float(dl_rec), 4),
                "F1-Score": round(float(dl_f1), 4),
            },
        ]
    )
    print("\nTabella Comparativa Finale:")
    print(comparison_df.to_string(index=False))
    comparison_df.to_csv(PLOTS_DIR / "models_comparison.csv", index=False)

    # Plot 10: Barplot raggruppato comparativo
    melted = comparison_df.melt(id_vars="Modello", var_name="Metrica", value_name="Valore")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(
        data=melted,
        x="Metrica",
        y="Valore",
        hue="Modello",
        palette=["#3498db", "#2ecc71"],
        ax=ax,
    )
    ax.set_ylim(0.75, 1.0)
    ax.set_title("Confronto Performance sul Test Set: FastText vs Word2Vec + Conv1D-BiLSTM")
    ax.set_ylabel("Punteggio")
    ax.set_xlabel("Metrica di Valutazione")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", padding=3, fontsize=9, fontweight="bold")
    ax.legend(title="Modello", loc="lower right")
    save_fig("10_models_comparison.png")

    # Error Analysis sul modello migliore (per F1-Score)
    if dl_f1 >= ft_f1:
        best_name = "Word2Vec + Conv1D-BiLSTM"
        best_preds, best_probs = dl_preds, dl_probs
    else:
        best_name = "FastText (Supervised, wordNgrams=2)"
        best_preds, best_probs = ft_preds, ft_probs

    mis_idx = np.where(best_preds != y_test)[0]
    # Ordina per "confidenza dell'errore" (casi più istruttivi, es. sarcasmo o recensioni miste)
    conf_error = np.abs(best_probs[mis_idx] - y_test[mis_idx])
    top_err_idx = mis_idx[np.argsort(-conf_error)[:5]]

    print(f"\nError Analysis — Top 5 errori del modello migliore ({best_name}):")
    error_records = []
    for rank, idx in enumerate(top_err_idx, start=1):
        rec = {
            "rank": rank,
            "true_label": "positive" if y_test[idx] == 1 else "negative",
            "pred_label": "positive" if best_preds[idx] == 1 else "negative",
            "prob_positive": round(float(best_probs[idx]), 4),
            "original_review": raw_test[idx][:450],
            "cleaned_review": X_test[idx][:350],
        }
        error_records.append(rec)
        print(f"\n  Errore #{rank} | Reale: {rec['true_label']} | Predetta: {rec['pred_label']} (P(pos)={rec['prob_positive']})")
        print(f"    Originale: {rec['original_review']}...")
        print(f"    Pulito   : {rec['cleaned_review']}...")

    pd.DataFrame(error_records).to_csv(PLOTS_DIR / "error_analysis.csv", index=False)

    summary["models"] = comparison_df.to_dict(orient="records")
    summary["best_model"] = best_name
    summary["dl_epochs_trained"] = int(len(hist_df))
    summary["error_analysis"] = error_records
    summary["total_runtime_seconds"] = round(time.time() - t0, 1)

    with open(PLOTS_DIR / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Pulizia file temporanei FastText
    for tmp in (train_ft_path, test_ft_path):
        if tmp.exists():
            tmp.unlink()

    print(f"\nPipeline completata con successo in {summary['total_runtime_seconds']}s!")
    print(f"Grafici e report salvati in: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
