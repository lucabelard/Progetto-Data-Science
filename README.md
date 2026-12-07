# 🍸 BarmanBot (Rasa 3.6 + Telegram)

Chatbot *goal-oriented* in italiano basato su **Rasa 3.6.6** e collegato a **Telegram**, che funge da assistente barman/mixologist a partire dal dataset *TheCocktailDB* (`all_drinks.csv`).

## Funzionalità Principali
- **Ricette + Foto** con *fuzzy matching* (`rapidfuzz`) per tollerare errori di battitura (es. *"Mojto"* → **Mojito**).
- **Ricerca per distillato/ingrediente** (es. *"Che cocktail posso fare con il gin?"*).
- **Mocktail analcolici** con suggerimenti e immagine.
- **Cocktail casuale (`ask_random_cocktail`)**: estrazione a sorpresa di un drink dal catalogo con foto, ricetta e pulsante per estrarne un altro.
- **Form 1 — Cosa ho in casa (`pantry_match_form`)**: set-matching intelligente ($R \cap U$, $R - U$, % copertura) con normalizzazione ITA → ENG, bottoni Telegram e foto del miglior risultato.
- **Form 2 — Consigliami un drink (`recommend_cocktail_form`)**: filtro guidato per alcolico/analcolico, categoria e numero massimo di ingredienti con validazione numerica (2–15).
- **Fallback progressivo** (reset gentile dopo 3 errori consecutivi) e interruzione form via `stop` / `annulla`.

## Setup Ambiente (Python 3.10)
```powershell
# Crea ambiente virtuale Python 3.10 (con uv oppure python 3.10 / conda)
uv venv .venv --python 3.10
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

## Preprocessing Dataset e Addestramento
```powershell
# 1. Pulizia dataset (scarica automaticamente da TheCocktailDB se all_drinks.csv non è presente)
python dataset/preprocess.py

# 2. Validazione e addestramento modello Rasa
rasa data validate
rasa train

# 3. Test NLU interattivo
rasa shell nlu
```

## Avvio con Telegram (3 Terminali)
Prima di avviare, inserisci il token del bot, lo username e l'URL `ngrok` in `credentials.yml`.

1. **Terminale 1 (Action Server):**
   ```powershell
   rasa run actions
   ```
2. **Terminale 2 (Tunnel HTTPS):**
   ```powershell
   ngrok http 5005
   ```
3. **Terminale 3 (Rasa Server):**
   ```powershell
   rasa run --enable-api
   ```
