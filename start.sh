#!/usr/bin/env bash
set -e

# Avvia l'Action Server in background (porta 5055)
rasa run actions &

# Avvia il server Rasa sulla porta 7860 richiesta da Hugging Face Spaces
exec rasa run --enable-api --port 7860 --cors "*"
