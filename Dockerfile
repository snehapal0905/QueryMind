# Single container for hosting: FastAPI serves the API and the built React app on one port.
# (For local use with separate services see docker-compose.yml.)
#   docker build -t querymind . && docker run -p 8000:8000 querymind   -> http://localhost:8000
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ .
RUN npm run build

FROM python:3.12-slim
WORKDIR /app/backend
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt "psycopg[binary]>=3.1"
COPY backend/ .
COPY datasets/ /app/datasets/
COPY --from=web /web/dist ./static
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
