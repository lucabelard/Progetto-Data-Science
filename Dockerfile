FROM python:3.10-slim

WORKDIR /app

# Evita prompt interattivi e buffer su stdout
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib

# Dipendenze di sistema minime
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Installa le dipendenze Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia il progetto
COPY . .

# Addestra il modello Rasa in fase di build
RUN rasa train

# Rende eseguibile lo script di avvio e apre la porta 7860 (Hugging Face Spaces)
RUN chmod +x start.sh
EXPOSE 7860

CMD ["./start.sh"]
