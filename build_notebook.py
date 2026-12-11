"""Genera il notebook Jupyter/Colab Sentiment_Analysis_IMDB_50K.ipynb con celle ben strutturate."""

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
        """# Sentiment Analysis su IMDB 50K Movie Reviews

Notebook completo (compatibile con **Google Colab** e **Jupyter**) per l'analisi NLP e la classificazione del sentiment sul dataset **IMDB 50K Movie Reviews**.

### Pipeline implementata
1. **Caricamento ed EDA** (bilanciamento classi, pulizia duplicati, distribuzione lunghezza recensioni).
2. **Pre-processing Avanzato del Testo** (HTML, URL/menzioni, contrazioni inglesi, lowercasing, normalizzazione caratteri ripetuti, rimozione punteggiatura/numeri, stopwords con preservazione delle negazioni, lemmatizzazione).
3. **Analisi Lessicale e Visiva** (WordCloud generale e comparative, Top 20 parole per classe, polarità e soggettività con TextBlob).
4. **Train/Test Split Stratificato (80/20) e Baseline** (TextBlob lessicale su testo naturale + TF-IDF & Logistic Regression).
5. **Approccio 1 — FastText Supervisionato** (`wordNgrams=2`, subword n-grams `minn=3, maxn=6`, valutazione e matrice di confusione).
6. **Approccio 2 — Word2Vec (Skip-gram, `min_count=5`, 10 epoche) + Rete Neurale Conv1D-BiLSTM regolarizzata** (embedding congelato, `SpatialDropout1D`, `MaxPooling1D`, `GlobalMaxPooling1D`, `ReduceLROnPlateau` + `EarlyStopping`, curve di apprendimento, valutazione).
7. **Confronto Finale dei 4 Paradigmi e Error Analysis**."""
    ),
    nbf.v4.new_code_cell(
        """# Decommentare in ambiente Google Colab per installare le dipendenze mancanti:
# !pip install -q contractions wordcloud textblob gensim fasttext-wheel beautifulsoup4 datasets"""
    ),
    nbf.v4.new_markdown_cell("## 0. Import Librerie, Seed di Riproducibilità e Configurazione"),
    nbf.v4.new_code_cell(
        """import html
import os
import random
import re
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)

import numpy as np
np.random.seed(SEED)

import pandas as pd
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import tensorflow as tf
tf.random.set_seed(SEED)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Bidirectional,
    Conv1D,
    Dense,
    Dropout,
    Embedding,
    GlobalMaxPooling1D,
    LSTM,
    MaxPooling1D,
    SpatialDropout1D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
})

PLOTS_DIR = Path("output_plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

for res in ("stopwords", "punkt", "punkt_tab", "wordnet", "omw-1.4"):
    try:
        nltk.download(res, quiet=True)
    except Exception:
        pass

def save_and_show(filename: str):
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()
"""
    ),
    nbf.v4.new_markdown_cell("## Step 1: Caricamento ed Exploratory Data Analysis (EDA)"),
    nbf.v4.new_code_cell(
        """DATA_PATH = Path("IMDB Dataset.csv")
if not DATA_PATH.exists():
    # Scarica automaticamente il dataset da HuggingFace se non presente in locale/Colab
    from datasets import load_dataset
    ds = load_dataset("stanfordnlp/imdb")
    rows = []
    for sp in ("train", "test"):
        for txt, lbl in zip(ds[sp]["text"], ds[sp]["label"]):
            rows.append({"review": txt, "sentiment": "positive" if int(lbl) == 1 else "negative"})
    pd.DataFrame(rows).sample(frac=1.0, random_state=SEED).to_csv(DATA_PATH, index=False)

df = pd.read_csv(DATA_PATH, encoding="utf-8")
print("Shape iniziale:", df.shape)
display(df.head())
print("\\nInfo:")
df.info()
print("\\nValori nulli:\\n", df.isnull().sum())
print("Record duplicati:", df.duplicated().sum())

# Pulizia strutturale
df.dropna(subset=["review", "sentiment"], inplace=True)
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)
print("\\nShape dopo pulizia strutturale:", df.shape)
print("\\nConteggio classi:\\n", df["sentiment"].value_counts())

palette = {"positive": "#2ecc71", "negative": "#e74c3c"}
fig, ax = plt.subplots(figsize=(7, 5))
sns.countplot(data=df, x="sentiment", order=["positive", "negative"], palette=palette, ax=ax)
ax.set_title("Distribuzione delle Classi Target (IMDB 50K)")
ax.set_xlabel("Sentiment")
ax.set_ylabel("Numero di Recensioni")
for c in ax.containers:
    ax.bar_label(c, fmt="%d", padding=4, fontweight="bold")
save_and_show("01_class_balance.png")"""
    ),
    nbf.v4.new_code_cell(
        """# Analisi della lunghezza delle recensioni
df["char_count"] = df["review"].str.len()
df["word_count"] = df["review"].str.split().str.len()

display(df.groupby("sentiment")[["char_count", "word_count"]].describe())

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
axes[1].set_title("Boxplot Lunghezza Parole per Sentiment")
axes[1].set_xlabel("Sentiment")
axes[1].set_ylabel("Numero di Parole")
save_and_show("02_review_length_distribution.png")"""
    ),
    nbf.v4.new_markdown_cell(
        """## Step 2: Pre-processing Avanzato del Testo

La funzione modulare `clean_text(text)` esegue in ordine:
1. Rimozione markup HTML (`BeautifulSoup` + unescape entità HTML).
2. Rimozione URL e menzioni (`http\\S+|www\\S+`, `@\\w+`).
3. Espansione delle contrazioni inglesi (`contractions.fix`) prima di rimuovere la punteggiatura.
4. Lowercasing.
5. Normalizzazione caratteri ripetuti (`goooood` → `good`).
6. Rimozione punteggiatura e numeri (`[^a-z\\s]`).
7. Rimozione stop words inglesi **preservando le negazioni chiave** (`not`, `no`, `never`, `nor`, `neither`, `cannot`, ecc.) per non invertire la polarità di espressioni come *"not good"*.
8. Lemmatizzazione con `WordNetLemmatizer`."""
    ),
    nbf.v4.new_code_cell(
        """stop_words = set(stopwords.words("english")) - {
    "no", "not", "nor", "neither", "never", "none",
    "nothing", "nowhere", "hardly", "barely", "scarcely",
    "cannot", "against", "without",
}
lemmatizer = WordNetLemmatizer()
_lemma_cache = {}

HTML_TAG_RE = re.compile(r"<.*?>")
URL_RE = re.compile(r"http\\S+|www\\S+")
MENTION_RE = re.compile(r"@\\w+")
REPEAT_CHAR_RE = re.compile(r"(.)\\1{2,}")
NON_ALPHA_RE = re.compile(r"[^a-z\\s]")
MULTISPACE_RE = re.compile(r"\\s+")

def _lemmatize(tok: str) -> str:
    res = _lemma_cache.get(tok)
    if res is None:
        res = lemmatizer.lemmatize(tok)
        _lemma_cache[tok] = res
    return res

def strip_html_for_textblob(text: str) -> str:
    if not isinstance(text, str):
        return ""
    if "<" in text and ">" in text:
        text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    text = html.unescape(HTML_TAG_RE.sub(" ", text))
    text = URL_RE.sub(" ", text)
    return MULTISPACE_RE.sub(" ", text).strip()

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    if "<" in text and ">" in text:
        text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    text = html.unescape(HTML_TAG_RE.sub(" ", text))
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = contractions.fix(text)
    text = text.lower()
    text = REPEAT_CHAR_RE.sub(r"\\1\\1", text)
    text = NON_ALPHA_RE.sub(" ", text)
    text = MULTISPACE_RE.sub(" ", text).strip()
    tokens = [_lemmatize(tok) for tok in text.split() if tok not in stop_words and len(tok) > 1]
    return " ".join(tokens)

df["cleaned_review"] = df["review"].apply(clean_text)
df = df[df["cleaned_review"].str.len() > 0].reset_index(drop=True)

# Confronto visivo su 3 esempi
for i in range(3):
    print(f"=== Esempio {i+1} ({df.loc[i, 'sentiment']}) ===")
    print("ORIGINALE:", df.loc[i, "review"][:300], "...")
    print("PULITO   :", df.loc[i, "cleaned_review"][:300], "...\\n")"""
    ),
    nbf.v4.new_markdown_cell("## Step 3: Analisi Lessicale e Visiva (WordCloud & TextBlob)"),
    nbf.v4.new_code_cell(
        """pos_tokens, neg_tokens = Counter(), Counter()
for txt, sent in zip(df["cleaned_review"], df["sentiment"]):
    (pos_tokens if sent == "positive" else neg_tokens).update(txt.split())
all_tokens = pos_tokens + neg_tokens

# WordCloud Generale
wc_all = WordCloud(width=1200, height=600, background_color="white", colormap="viridis", max_words=150, random_state=SEED).generate_from_frequencies(all_tokens)
fig, ax = plt.subplots(figsize=(12, 6))
ax.imshow(wc_all, interpolation="bilinear")
ax.axis("off")
ax.set_title("WordCloud Generale — Corpus IMDB Pulito")
save_and_show("03_wordcloud_general.png")

# WordCloud Comparative (Positive vs Negative)
wc_pos = WordCloud(width=800, height=500, background_color="white", colormap="YlGnBu", max_words=120, random_state=SEED).generate_from_frequencies(pos_tokens)
wc_neg = WordCloud(width=800, height=500, background_color="white", colormap="OrRd", max_words=120, random_state=SEED).generate_from_frequencies(neg_tokens)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
axes[0].imshow(wc_pos, interpolation="bilinear")
axes[0].axis("off")
axes[0].set_title("WordCloud — Recensioni Positive")
axes[1].imshow(wc_neg, interpolation="bilinear")
axes[1].axis("off")
axes[1].set_title("WordCloud — Recensioni Negative")
save_and_show("04_wordcloud_comparative.png")

# Top 20 parole per classe
pos_df = pd.DataFrame(pos_tokens.most_common(20), columns=["word", "count"]).iloc[::-1]
neg_df = pd.DataFrame(neg_tokens.most_common(20), columns=["word", "count"]).iloc[::-1]

max_freq = max(int(pos_df["count"].max()), int(neg_df["count"].max())) * 1.08
fig, axes = plt.subplots(1, 2, figsize=(15, 7))
axes[0].barh(pos_df["word"], pos_df["count"], color="#2ecc71", edgecolor="#1e8449")
axes[0].set_xlim(0, max_freq)
axes[0].set_title("Top 20 Parole — Recensioni Positive")
axes[0].set_xlabel("Frequenza")
axes[1].barh(neg_df["word"], neg_df["count"], color="#e74c3c", edgecolor="#922b21")
axes[1].set_xlim(0, max_freq)
axes[1].set_title("Top 20 Parole — Recensioni Negative")
axes[1].set_xlabel("Frequenza")
save_and_show("05_top20_words_per_class.png")"""
    ),
    nbf.v4.new_code_cell(
        """# Analisi Lessicale con TextBlob su testo naturale senza HTML (campione stratificato 10.000 recensioni)
tb_sample = (
    df.groupby("sentiment", group_keys=False)
    .apply(lambda g: g.sample(n=min(5000, len(g)), random_state=SEED))
    .reset_index(drop=True)
)
tb_texts = [strip_html_for_textblob(t) for t in tb_sample["review"]]
tb_sample["polarity"] = [TextBlob(t).sentiment.polarity for t in tb_texts]
tb_sample["subjectivity"] = [TextBlob(t).sentiment.subjectivity for t in tb_texts]

display(tb_sample.groupby("sentiment")[["polarity", "subjectivity"]].agg(["mean", "median", "std"]))

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
sns.scatterplot(
    data=tb_sample.sample(n=2500, random_state=SEED),
    x="polarity", y="subjectivity", hue="sentiment",
    palette=palette, alpha=0.4, s=22, ax=axes[0],
)
axes[0].axvline(0.0, color="#1f2937", linestyle="--", linewidth=1.2)
axes[0].set_title("TextBlob: Polarità vs Soggettività (campione 2.500)")
axes[0].set_xlabel("Polarity (-1 = Negativa, +1 = Positiva)")
axes[0].set_ylabel("Subjectivity (0 = Oggettiva, 1 = Soggettiva)")

sns.boxplot(data=tb_sample, x="sentiment", y="polarity", order=["positive", "negative"], palette=palette, ax=axes[1])
axes[1].axhline(0.0, color="#1f2937", linestyle="--", linewidth=1.2)
axes[1].set_title("Distribuzione Polarità TextBlob per Classe Reale")
axes[1].set_xlabel("Sentiment Reale")
axes[1].set_ylabel("Polarity TextBlob")
save_and_show("06_textblob_polarity_subjectivity.png")"""
    ),
    nbf.v4.new_markdown_cell("## Step 4: Suddivisione Train / Test Set (80/20 Stratificato) e Baseline"),
    nbf.v4.new_code_cell(
        """df["label"] = (df["sentiment"] == "positive").astype(int)
X_train, X_test, y_train, y_test, raw_train, raw_test = train_test_split(
    df["cleaned_review"].values,
    df["label"].values,
    df["review"].values,
    test_size=0.20,
    stratify=df["label"].values,
    random_state=SEED,
)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# Baseline 1: TextBlob lessicale (non supervisionato) sul Test Set
tb_test_pol = np.array([TextBlob(strip_html_for_textblob(t)).sentiment.polarity for t in raw_test])
tb_preds = (tb_test_pol >= 0.0).astype(int)
tb_acc = accuracy_score(y_test, tb_preds)
tb_prec, tb_rec, tb_f1, _ = precision_recall_fscore_support(y_test, tb_preds, average="binary")
print("\\n=== Baseline Lessicale: TextBlob ===")
print(classification_report(y_test, tb_preds, target_names=["Negative (0)", "Positive (1)"], digits=4))

# Baseline 2: Classificatore classico discriminativo (TF-IDF 1-2 gram + Logistic Regression)
lr_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True)),
    ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
])
lr_pipeline.fit(X_train, y_train)
lr_preds = lr_pipeline.predict(X_test)
lr_acc = accuracy_score(y_test, lr_preds)
lr_prec, lr_rec, lr_f1, _ = precision_recall_fscore_support(y_test, lr_preds, average="binary")
print("\\n=== Baseline Classica: TF-IDF + Logistic Regression ===")
print(classification_report(y_test, lr_preds, target_names=["Negative (0)", "Positive (1)"], digits=4))"""
    ),
    nbf.v4.new_markdown_cell("## Step 5: Approccio 1 — Classificazione con FastText (Bigrammi + Subword)"),
    nbf.v4.new_code_cell(
        """with open("train.ft.txt", "w", encoding="utf-8") as f:
    for text, lbl in zip(X_train, y_train):
        f.write(f"__label__{lbl} {text}\\n")

with open("test.ft.txt", "w", encoding="utf-8") as f:
    for text, lbl in zip(X_test, y_test):
        f.write(f"__label__{lbl} {text}\\n")

ft_model = fasttext.train_supervised(
    input="train.ft.txt",
    lr=0.5,
    epoch=25,
    wordNgrams=2,
    minn=3,
    maxn=6,
    dim=100,
    loss="softmax",
    verbose=0,
)

ft_preds, ft_probs = [], []
for text in X_test:
    labels, probs = ft_model.predict(text, k=2)
    pred = int(labels[0].replace("__label__", ""))
    ft_preds.append(pred)
    prob_pos = float(probs[0]) if pred == 1 else float(1.0 - probs[0])
    ft_probs.append(float(np.clip(prob_pos, 0.0, 1.0)))

ft_preds = np.array(ft_preds)
ft_probs = np.array(ft_probs)
ft_acc = accuracy_score(y_test, ft_preds)
ft_prec, ft_rec, ft_f1, _ = precision_recall_fscore_support(y_test, ft_preds, average="binary")

print(classification_report(y_test, ft_preds, target_names=["Negative (0)", "Positive (1)"], digits=4))

cm_ft = confusion_matrix(y_test, ft_preds)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(cm_ft, annot=True, fmt="d", cmap="Blues", xticklabels=["Negative (0)", "Positive (1)"], yticklabels=["Negative (0)", "Positive (1)"], cbar=False, annot_kws={"size": 13, "weight": "bold"}, ax=ax)
ax.set_title(f"Matrice di Confusione — FastText (Acc: {ft_acc:.4f})")
ax.set_xlabel("Classe Predetta")
ax.set_ylabel("Classe Reale")
save_and_show("07_confusion_matrix_fasttext.png")"""
    ),
    nbf.v4.new_markdown_cell("## Step 6: Approccio 2 — Word2Vec (Skip-gram) + Rete Neurale Conv1D-BiLSTM"),
    nbf.v4.new_code_cell(
        """# 6.1 Addestramento Word2Vec (Skip-gram, min_count=5, 10 epoche) sul solo Training Set
tokenized_train = [txt.split() for txt in X_train]
w2v_model = Word2Vec(
    sentences=tokenized_train,
    vector_size=100,
    window=5,
    min_count=5,
    workers=4,
    sg=1,
    seed=SEED,
    epochs=10,
)

for term in ("movie", "boring", "masterpiece"):
    if term in w2v_model.wv:
        print(f"Most similar to '{term}':", w2v_model.wv.most_similar(term, topn=5))

# 6.2 Tokenizzazione Keras (solo Training Set) e Padding
MAX_VOCAB, MAX_LEN, EMBEDDING_DIM = 20000, 250, 100
tokenizer = Tokenizer(num_words=MAX_VOCAB, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=MAX_LEN, padding="post", truncating="post")
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=MAX_LEN, padding="post", truncating="post")

# 6.3 Costruzione Embedding Matrix
vocab_size = min(MAX_VOCAB, len(tokenizer.word_index) + 1)
embedding_matrix = np.zeros((vocab_size, EMBEDDING_DIM), dtype=np.float32)
for word, idx in tokenizer.word_index.items():
    if idx < vocab_size and word in w2v_model.wv:
        embedding_matrix[idx] = w2v_model.wv[word]"""
    ),
    nbf.v4.new_code_cell(
        """# 6.4 Architettura Conv1D + MaxPooling1D + BiLSTM + GlobalMaxPooling1D regolarizzata
dl_model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM, weights=[embedding_matrix], input_length=MAX_LEN, trainable=False),
    SpatialDropout1D(0.25),
    Conv1D(filters=128, kernel_size=5, activation="relu"),
    MaxPooling1D(pool_size=2),
    Bidirectional(LSTM(64, dropout=0.2, return_sequences=True)),
    GlobalMaxPooling1D(),
    Dropout(0.4),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid"),
])
dl_model.compile(optimizer=Adam(learning_rate=1e-3), loss="binary_crossentropy", metrics=["accuracy"])
dl_model.summary()

reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1)
early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1)
history = dl_model.fit(
    X_train_seq, y_train,
    validation_split=0.15,
    batch_size=128,
    epochs=12,
    callbacks=[reduce_lr, early_stop],
    verbose=1,
)"""
    ),
    nbf.v4.new_code_cell(
        """# 6.5 Curve di Apprendimento e Valutazione sul Test Set
hist_df = pd.DataFrame(history.history)
epochs_range = list(range(1, len(hist_df) + 1))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(epochs_range, hist_df["loss"], "o-", label="Training Loss", linewidth=2)
axes[0].plot(epochs_range, hist_df["val_loss"], "s--", label="Validation Loss", linewidth=2)
axes[0].set_xticks(epochs_range)
axes[0].set_title("Curve di Apprendimento — Loss")
axes[0].set_xlabel("Epoca")
axes[0].set_ylabel("Binary Cross-Entropy Loss")
axes[0].legend()

axes[1].plot(epochs_range, hist_df["accuracy"], "o-", label="Training Accuracy", linewidth=2)
axes[1].plot(epochs_range, hist_df["val_accuracy"], "s--", label="Validation Accuracy", linewidth=2)
axes[1].set_xticks(epochs_range)
axes[1].set_title("Curve di Apprendimento — Accuracy")
axes[1].set_xlabel("Epoca")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
save_and_show("08_dl_learning_curves.png")

dl_probs = dl_model.predict(X_test_seq, batch_size=256, verbose=0).ravel()
dl_preds = (dl_probs >= 0.5).astype(int)
dl_acc = accuracy_score(y_test, dl_preds)
dl_prec, dl_rec, dl_f1, _ = precision_recall_fscore_support(y_test, dl_preds, average="binary")

print(classification_report(y_test, dl_preds, target_names=["Negative (0)", "Positive (1)"], digits=4))

cm_dl = confusion_matrix(y_test, dl_preds)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(cm_dl, annot=True, fmt="d", cmap="Greens", xticklabels=["Negative (0)", "Positive (1)"], yticklabels=["Negative (0)", "Positive (1)"], cbar=False, annot_kws={"size": 13, "weight": "bold"}, ax=ax)
ax.set_title(f"Matrice di Confusione — Word2Vec + Conv1D-BiLSTM (Acc: {dl_acc:.4f})")
ax.set_xlabel("Classe Predetta")
ax.set_ylabel("Classe Reale")
save_and_show("09_confusion_matrix_w2v_bilstm.png")"""
    ),
    nbf.v4.new_markdown_cell("## Step 7: Confronto Finale dei Modelli e Error Analysis"),
    nbf.v4.new_code_cell(
        """comparison_df = pd.DataFrame([
    {"Modello": "TextBlob (Lessicale)", "Accuracy": round(float(tb_acc), 4), "Precision": round(float(tb_prec), 4), "Recall": round(float(tb_rec), 4), "F1-Score": round(float(tb_f1), 4)},
    {"Modello": "TF-IDF + Logistic Regression", "Accuracy": round(float(lr_acc), 4), "Precision": round(float(lr_prec), 4), "Recall": round(float(lr_rec), 4), "F1-Score": round(float(lr_f1), 4)},
    {"Modello": "FastText (wordNgrams=2, subword 3-6)", "Accuracy": round(float(ft_acc), 4), "Precision": round(float(ft_prec), 4), "Recall": round(float(ft_rec), 4), "F1-Score": round(float(ft_f1), 4)},
    {"Modello": "Word2Vec + Conv1D-BiLSTM", "Accuracy": round(float(dl_acc), 4), "Precision": round(float(dl_prec), 4), "Recall": round(float(dl_rec), 4), "F1-Score": round(float(dl_f1), 4)},
])
display(comparison_df)

melted = comparison_df.melt(id_vars="Modello", var_name="Metrica", value_name="Valore")
fig, ax = plt.subplots(figsize=(11.5, 6.2))
sns.barplot(data=melted, x="Metrica", y="Valore", hue="Modello", palette=["#95a5a6", "#f39c12", "#3498db", "#2ecc71"], ax=ax)
ax.set_ylim(0.50, 1.04)
ax.set_title("Confronto Performance sul Test Set: Lessicale vs Classico vs Embedding vs Deep Learning", pad=42)
ax.set_ylabel("Punteggio")
ax.set_xlabel("Metrica")
for c in ax.containers:
    ax.bar_label(c, fmt="%.4f", padding=3, fontsize=8.5, fontweight="bold")
ax.legend(title="Modello", loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=True)
save_and_show("10_models_comparison.png")

# Error Analysis sul modello migliore tra FastText e Conv1D-BiLSTM
candidates = [
    ("FastText (wordNgrams=2, subword 3-6)", ft_f1, ft_preds, ft_probs),
    ("Word2Vec + Conv1D-BiLSTM", dl_f1, dl_preds, dl_probs),
]
best_name, _, best_preds, best_probs = max(candidates, key=lambda x: x[1])

mis_idx = np.where(best_preds != y_test)[0]
top_err_idx = mis_idx[np.argsort(-np.abs(best_probs[mis_idx] - y_test[mis_idx]))[:5]]

print(f"Top 5 errori del modello migliore ({best_name}):\\n")
for rank, idx in enumerate(top_err_idx, start=1):
    print(f"Errore #{rank} | Reale: {'positive' if y_test[idx]==1 else 'negative'} | Predetta: {'positive' if best_preds[idx]==1 else 'negative'} | P(pos)={np.clip(best_probs[idx], 0.0, 1.0):.4f}")
    print("Originale:", raw_test[idx][:400], "...")
    print("Pulito   :", X_test[idx][:300], "...\\n")"""
    ),
]

nb["cells"] = cells
out_path = Path(__file__).resolve().parent / "Sentiment_Analysis_IMDB_50K.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Generato notebook: {out_path}")
