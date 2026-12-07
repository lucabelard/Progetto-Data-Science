<div align="center">

# 🍸 BarmanBot — Assistente Mixology in Italiano

**Chatbot *goal-oriented* basato su Rasa 3.6.6, dataset TheCocktailDB e integrazione Telegram**

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Rasa](https://img.shields.io/badge/Rasa-3.6.6-5A17EE?style=for-the-badge&logo=rasa&logoColor=white)](https://rasa.com/)
[![Telegram](https://img.shields.io/badge/Telegram-Bot%20API-26A5E4?style=for-the-badge&logo=telegram&logoColor=white)](https://core.telegram.org/bots)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Processing-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![RapidFuzz](https://img.shields.io/badge/RapidFuzz-Fuzzy%20Matching-0F766E?style=for-the-badge)](https://github.com/rapidfuzz/RapidFuzz)
[![UNIVPM](https://img.shields.io/badge/UNIVPM-Data%20Science-1A365D?style=for-the-badge)](https://www.univpm.it/)

*Progetto di Data Science — Corso di Laurea Magistrale in Ingegneria Informatica e dell'Automazione (A.A. 2026/2027)*

</div>

---

## 📌 Panoramica

**BarmanBot** è un agente conversazionale *goal-oriented* in lingua italiana progettato per aiutare l'utente nella scoperta e nella preparazione di cocktail a partire dal catalogo pubblico **TheCocktailDB** (**441 ricette** e **300 ingredienti distinti**).

A differenza dei modelli generativi, BarmanBot utilizza **Rasa NLU** (`DIETClassifier`) e **Rasa Core** (`RulePolicy`, `MemoizationPolicy`, `TEDPolicy`) per estrarre risposte verificate e deterministiche dal dataset locale, evitando allucinazioni su ingredienti, dosi e procedimenti.

<p align="center">
  <img src="Relazione%20Chatbot/capitolo1/img/fig01_architettura_barmanbot.png" alt="Architettura BarmanBot" width="90%">
</p>

---

## ✨ Funzionalità Principali

| Funzionalità | Descrizione |
| :--- | :--- |
| 📖 **Ricerca ricetta + Fuzzy Matching** | Mostra foto, categoria, bicchiere, ingredienti tradotti in italiano e preparazione. Tollera refusi di digitazione tramite `rapidfuzz` (`WRatio >= 75`, es. *"Mojto"* → **Mojito**). |
| 🥃 **Ricerca per distillato** | Filtra il catalogo per ingrediente base (es. *gin, rum bianco, vodka*) con normalizzazione ITA → ENG e bottoni inline diretti alle ricette. |
| 🍹 **Mocktail analcolici** | Estrae fino a 5 cocktail analcolici con anteprima fotografica e pulsanti rapidi. |
| 🎰 **Sorprendimi (Cocktail casuale)** | Estrae un drink a sorpresa dall'intero ricettario (`ask_random_cocktail`) con foto, scheda completa e pulsante di riestrazione. |
| 🏠 **Cosa ho in casa (`pantry_match_form`)** | Algoritmo insiemistico di *set-matching* ($C(R, U) = \frac{\|M\|}{\|E\|} \cdot 100$) che esclude le scorte base (*ghiaccio, acqua*) e restituisce la **Top-3** con percentuale di copertura e ingredienti mancanti. |
| 🎲 **Consigliami un cocktail (`recommend_cocktail_form`)** | Form guidato su tre criteri (*alcolico/analcolico*, *categoria*, *numero massimo ingredienti* in $[2, 15]$) con validazione immediata. |
| 🛡️ **Navigazione sicura & Fallback** | Supporto al ritorno indietro (`__back__`), annullamento immediato (`/stop` con reset degli slot) e fallback progressivo a 3 livelli con `UserUtteranceReverted()`. |

---

## 🗂️ Struttura del Progetto

```text
Progetto-Data-Science/
├── actions/
│   └── actions.py            # 10 classi Python (Action e FormValidationAction)
├── data/
│   ├── nlu.yml               # 283 esempi su 15 intent, 11 sinonimi, 2 lookup table
│   ├── rules.yml             # 16 regole deterministiche (comandi, form, fallback)
│   └── stories.yml           # 7 conversazioni multi-turno per TEDPolicy
├── dataset/
│   ├── preprocess.py         # Download API TheCocktailDB e pulizia dataset
│   ├── all_drinks.csv        # Dataset grezzo (441 × 51)
│   ├── drinks_clean.csv      # Catalogo pulito usato dal bot (441 × 9)
│   ├── lookup_cocktails.txt  # 441 nomi di cocktail
│   └── lookup_ingredients.txt# 300 ingredienti distinti
├── Relazione Chatbot/
│   └── main.pdf              # Relazione tecnica completa (LaTeX)
├── config.yml                # Pipeline NLU (char_wb + DIET) e policy Core
├── domain.yml                # Intent, entità, 7 slot, 2 form, bottoni e azioni
├── endpoints.yml             # Endpoint Action Server (http://localhost:5055/webhook)
├── credentials_local.yml     # Configurazione REST per test locali
└── requirements.txt          # Dipendenze Python 3.10 (rasa==3.6.6, pandas, rapidfuzz)
```

> **🔒 Sicurezza credenziali:** `credentials.yml` (contenente `access_token` e `webhook_url` di Telegram) è escluso dal tracciamento Git tramite `.gitignore` per evitare l'esposizione di chiavi segrete.

---

## ⚙️ Installazione e Setup (Windows / PowerShell)

### 1. Creazione ambiente virtuale (`Python 3.10`)
```powershell
uv venv .venv --python 3.10
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```
*(In alternativa è possibile creare l'ambiente con `python -m venv .venv` e installare con `pip install -r requirements.txt`.)*

### 2. Preprocessing, validazione e training
```powershell
# 1. Genera drinks_clean.csv e lookup table (scarica da TheCocktailDB se assente)
python dataset/preprocess.py

# 2. Verifica coerenza tra domain.yml, nlu.yml, rules.yml e stories.yml
.\.venv\Scripts\rasa.exe data validate

# 3. Addestramento congiunto NLU + Core
.\.venv\Scripts\rasa.exe train
```

---

## 🚀 Avvio e Collegamento a Telegram

1. Crea un bot su Telegram tramite **`@BotFather`** (`/newbot`) e copia il token ricevuto.
2. Crea/aggiorna il file locale **`credentials.yml`** nella root del progetto:
   ```yaml
   rest:

   telegram:
     access_token: "<TELEGRAM_BOT_ACCESS_TOKEN>"
     verify: "<USERNAME_BOT>"
     webhook_url: "https://<DOMINIO_NGROK>/webhooks/telegram/webhook"
   ```
3. Avvia i **3 processi** in tre terminali separati:

```powershell
# Terminale 1 — Action Server (porta 5055)
.\.venv\Scripts\rasa.exe run actions

# Terminale 2 — Tunnel HTTPS pubblico verso localhost:5005
ngrok http 5005

# Terminale 3 — Server Rasa principale (porta 5005)
.\.venv\Scripts\rasa.exe run --enable-api
```

### Test rapido in locale (senza Telegram)
```powershell
.\.venv\Scripts\rasa.exe shell nlu
# oppure con canale REST locale:
.\.venv\Scripts\rasa.exe run --enable-api --cors "*" --credentials credentials_local.yml
```

---

## 📄 Relazione Tecnica

La documentazione completa del progetto (analisi esplorativa del dataset, architettura Rasa NLU/Core, algoritmi Python e scenari di test reali su Telegram) è disponibile in:
- **[Relazione Chatbot/main.pdf](Relazione%20Chatbot/main.pdf)**

---

## 👥 Autori & Docenti

- **Studenti**: Altieri Andrea, Belardinelli Luca, Contursi Andrea, Flaiani Andrea
- **Docenti**: Prof. Ursino Domenico, Dott. Buratti Christopher
- **Corso**: Progetto di Data Science — Università Politecnica delle Marche
