ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    FILE_SERVER_ROOT=/data/files \
    FILE_SERVER_HOST=0.0.0.0 \
    FILE_SERVER_PORT=8080

RUN apt-get update \
    && apt-get install -y --no-install-recommends nfs-common util-linux ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY dockers/file_server/requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

COPY dockers/file_server/app.py /app/app.py
COPY dockers/file_server/entrypoint.sh /app/entrypoint.sh
COPY src/__init__.py /app/src/__init__.py
COPY src/file_browser.py /app/src/file_browser.py

RUN chmod +x /app/entrypoint.sh

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${FILE_SERVER_PORT}/health" || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
