# ДЗ1: инференс-сервер MNIST по Open Inference Protocol

Модель: [onnxmodelzoo/mnist-12](https://huggingface.co/onnxmodelzoo/mnist-12), распознавание рукописных цифр.
Протокол: REST v2 ([спецификация](docs/open-inference-protocol/specification/protocol/inference_rest.md)).

## Запуск

```bash
docker build -t oip-mnist .
docker run --rm -p 8080:8080 --cpus 4 --memory 16g oip-mnist
python3 scripts/fuzz.py http://localhost:8080
```

Swagger: http://localhost:8080/docs

## Эндпоинты

| Метод | Путь |
|---|---|
| GET | `/v2` |
| GET | `/v2/health/live`, `/v2/health/ready` |
| GET | `/v2/models/mnist[/versions/v1]` |
| GET | `/v2/models/mnist[/versions/v1]/ready` |
| POST | `/v2/models/mnist[/versions/v1]/infer` |

Вход `Input3`: FP32, `[N, 1, 28, 28]`, 1 ≤ N ≤ 256, значения пикселей 0..1 (белая цифра на чёрном).
Выход: FP32, `[N, 10]`, логиты (softmax не применён). Данные можно передать плоским или вложенным списком.

```bash
python3 -c 'import json;print(json.dumps({"inputs":[{"name":"Input3","datatype":"FP32","shape":[1,1,28,28],"data":[0]*784}]}))' \
  | curl -s -X POST localhost:8080/v2/models/mnist/infer -d @-
```

## Решения

- Инференс через `onnx.reference.ReferenceEvaluator`: в списке разрешённых зависимостей есть `onnx`, но нет `onnxruntime`. Для этой маленькой сети это миллисекунды на картинку, для крупных моделей не подойдёт.
- Некорректный ввод даёт 400/404/413 с `{"error": ...}`. Это проверяют тесты и фаззер.
- Модель вшита в образ, при запуске сеть не нужна.

Настройки через переменные окружения: `MODEL_NAME`, `MODEL_VERSION`, `MAX_BATCH`, `MAX_BODY_BYTES`, `WEB_CONCURRENCY`.

## CI/CD

`.github/workflows/ci.yml`: линтер и тесты → сборка → запуск контейнера, фаззинг, проверка размера (< 1 ГБ) → нагрузочный тест → публикация в `ghcr.io/<owner>/<repo>` с SBOM.

После первой публикации: GitHub → Packages → пакет → Package settings → Change visibility → **Public**.

## Kubernetes (ДЗ2)

Инструкция: [HW2.md](HW2.md), манифесты: `k8s/`.

## Разработка

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
```

Тесты используют копию архитектуры MNIST-12 со случайными весами, поэтому работают без сети.

Отчёт о нагрузке: [loadtest/REPORT.md](loadtest/REPORT.md).

## Готовый образ

```bash
docker pull ghcr.io/gadgit1/hw1-oip-mnist:1.0.0
docker run --rm -p 8080:8080 ghcr.io/gadgit1/hw1-oip-mnist:1.0.0
```
