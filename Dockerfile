# Single container for hosting: FastAPI serves the API and the built React app on one port.
# (For local use with separate services see docker-compose.yml.)
#   docker build -t querymind . && docker run -p 8000:8000 -v querymind-data:/data querymind   -> http://localhost:8000
# Uploads, accounts and history live in /data: without a volume there they are lost with the container.
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ .
RUN npm run build

FROM python:3.12-slim
WORKDIR /app/backend
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000 STORAGE_DIR=/data MPLCONFIGDIR=/tmp/matplotlib
# Without these, freed memory stays with each thread: 520 MB after light use instead of 366 MB, too much for a 512 MB host.
ENV MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY backend/requirements.txt .
# Linux wheels of xgboost pull in GPU libraries; the CPU build is much smaller. Tests are not run in the image.
RUN grep -v '^pytest' requirements.txt | sed 's/^xgboost/xgboost-cpu/' > run.txt \
    && pip install --no-cache-dir -r run.txt "psycopg[binary]>=3.1"
COPY backend/ .
COPY datasets/ /app/datasets/
COPY --from=web /web/dist ./static
RUN useradd --create-home querymind && mkdir -p /data && chown querymind /data
USER querymind
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health', timeout=4)"
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
