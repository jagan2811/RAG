FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

# Dependencies first so code changes don't reinstall them.
# CPU-only PyTorch from its own index (keeps the image small), then everything else from PyPI only:
# mixing both indexes in one install can make pip reject valid versions of common packages.
COPY requirements.txt constraints.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        "torch==$(grep -oP '^torch==\K[0-9.]+' constraints.txt)" \
    && pip install -r requirements.txt -c constraints.txt

# Bake the default embedding and reranker models into the image: no download at startup.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device='cpu')"

COPY src ./src

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data/raw /app/data/logs \
    && chown -R app:app /app/data /models
USER app

EXPOSE 8080 8501
CMD ["python", "-m", "src.api"]
