FROM python:3.12-slim-bookworm

WORKDIR /app

COPY backend/requirements.txt /tmp/backend.txt
COPY modul_ml/model_a/requirements.txt /tmp/model-a.txt
COPY modul_ml/triangulacja/requirements.txt /tmp/triangulacja.txt
COPY modul_ml/rozpoznawanie/requirements.txt /tmp/rozpoznawanie.txt

RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r /tmp/backend.txt \
 && pip install --no-cache-dir -r /tmp/model-a.txt \
 && pip install --no-cache-dir -r /tmp/triangulacja.txt \
 && grep -v '^pytest' /tmp/rozpoznawanie.txt > /tmp/rozpoznawanie-runtime.txt \
 && pip install --no-cache-dir -r /tmp/rozpoznawanie-runtime.txt

COPY backend /app/backend
COPY modul_ml /app/modul_ml
COPY dane /app/dane

WORKDIR /app/backend
ENV PYTHONUNBUFFERED=1
ENV PLIKI_KATALOG=/app/backend/pliki
ENV CD_WORKER=1

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]