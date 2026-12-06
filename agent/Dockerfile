# syntax=docker/dockerfile:1.7
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE=/models/fastembed

WORKDIR /srv

# chromadb client version must match the chroma server image (docker-compose uses the same variable).
ARG CHROMA_VERSION=1.5.6
COPY requirements.txt .
RUN pip install -r requirements.txt "chromadb==${CHROMA_VERSION}"

# Bake the CPU embedding model into the image, so nothing is downloaded at runtime.
ARG EMBED_MODEL=BAAI/bge-small-en-v1.5
ENV EMBED_MODEL=${EMBED_MODEL}
RUN python -c "import os; from fastembed import TextEmbedding; TextEmbedding(model_name=os.environ['EMBED_MODEL'], cache_dir=os.environ['FASTEMBED_CACHE'])"

RUN useradd --system --uid 10001 --create-home app \
 && mkdir -p /data /books \
 && chown -R app:app /data /models

COPY --chown=app:app app ./app

USER app
EXPOSE 8080

# One worker on purpose: conversation memory and ingest jobs live in this process.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
