FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    PORT=10000 \
    NANOFORGE_CHECKPOINT=artifacts/weights/sft_python_infer.pt \
    NANOFORGE_TOKENIZER_DIR=artifacts/tokenizer \
    NANOFORGE_DTYPE=auto \
    NANOFORGE_DEVICE=cpu \
    NANOFORGE_DEFAULT_MODE=sft \
    NANOFORGE_CPU_THREADS=2 \
    MALLOC_ARENA_MAX=2

WORKDIR /app

COPY requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY pyproject.toml ./
COPY src/nanoforge ./src/nanoforge
COPY artifacts/tokenizer ./artifacts/tokenizer

ARG NANOFORGE_WEIGHTS_URL=https://github.com/Ronitkapar/nano-forge/releases/download/v1.0.0-weights/sft_python_infer.pt
ENV NANOFORGE_WEIGHTS_URL=${NANOFORGE_WEIGHTS_URL}

RUN mkdir -p artifacts/weights && \
    if [ -n "${NANOFORGE_WEIGHTS_URL}" ]; then \
      python -c "import os, shutil, urllib.request; req = urllib.request.Request(os.environ['NANOFORGE_WEIGHTS_URL'], headers={'User-Agent': 'nano-forge-build/0.1'}); resp = urllib.request.urlopen(req, timeout=300); fh = open('artifacts/weights/sft_python_infer.pt.part', 'wb'); shutil.copyfileobj(resp, fh); fh.close(); resp.close(); os.replace('artifacts/weights/sft_python_infer.pt.part', 'artifacts/weights/sft_python_infer.pt')"; \
    fi

EXPOSE 10000

CMD ["sh", "-c", "exec uvicorn nanoforge.serve.app:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
