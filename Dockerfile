# Dockerfile untuk deploy API chatbot by.ficlo di Render
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Pasang library dulu agar langkah ini di-cache saat kode berubah
COPY requirements.txt .
RUN pip install -r requirements.txt

# Salin kode, model, dan indeks RAG
COPY . .
RUN mkdir -p logs

# Render menentukan port lewat variabel PORT (default 10000).
# Chatbot memanggil /predict-intent di server yang sama, jadi INTENT_API_URL
# diarahkan ke port yang sama saat server dinyalakan.
CMD ["sh", "-c", "export INTENT_API_URL=http://127.0.0.1:${PORT:-10000}/predict-intent && uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000}"]