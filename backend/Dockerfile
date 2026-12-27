FROM python:3.12-slim
WORKDIR /app/backend
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 STORAGE_DIR=/data MPLCONFIGDIR=/tmp/matplotlib
# Without these, freed memory stays with each thread: 520 MB after light use instead of 366 MB, too much for a 512 MB host.
ENV MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY backend/requirements.txt .
# Linux wheels of xgboost pull in GPU libraries; the CPU build is much smaller. Tests are not run in the image.
RUN grep -v '^pytest' requirements.txt | sed 's/^xgboost/xgboost-cpu/' > run.txt \
    && pip install --no-cache-dir -r run.txt "psycopg[binary]>=3.1"
COPY backend/ .
COPY datasets/ /app/datasets/
RUN useradd --create-home querymind && mkdir -p /data && chown querymind /data
USER querymind
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
