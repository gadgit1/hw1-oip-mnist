# syntax=docker/dockerfile:1
FROM python:3.12-slim AS deps
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    MODEL_PATH=/srv/models/model.onnx \
    WEB_CONCURRENCY=4 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1
WORKDIR /srv
COPY --from=deps /install /usr/local
# onnxmodelzoo/mnist-12, коммит зафиксирован для воспроизводимости
ADD --chmod=755 https://huggingface.co/onnxmodelzoo/mnist-12/resolve/1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5/mnist-12.onnx /srv/models/model.onnx
COPY app ./app
ARG APP_VERSION=dev
ENV APP_VERSION=$APP_VERSION
RUN useradd --uid 10001 --no-create-home app
USER 10001
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/v2/health/ready', timeout=2)"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
