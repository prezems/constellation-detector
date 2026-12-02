FROM python:3.11-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /repo

COPY modul_ml/requirements.txt /tmp/ml-requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r /tmp/ml-requirements.txt

COPY backend/requirements.txt /tmp/backend-requirements.txt
RUN pip install --no-cache-dir -r /tmp/backend-requirements.txt

COPY modul_ml /repo/modul_ml
COPY dane/figury_western.json /repo/dane/figury_western.json
COPY dane/figury_western.licencja.txt /repo/dane/figury_western.licencja.txt
COPY dane/hyg_v42.csv /repo/dane/hyg_v42.csv
COPY backend /repo/backend

ENV PYTHONPATH=/repo:/repo/backend
ENV PLIKI_KATALOG=/dane/pliki
ENV CD_WORKER=1
WORKDIR /repo/backend

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
