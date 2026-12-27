# ДЗ2: сервис в Kubernetes

Нужны: кластер с правами администратора, `kubectl`, доступ из кластера к `ghcr.io`, Docker Hub и Hugging Face,
для HPA нужен metrics-server (в minikube: `minikube addons enable metrics-server`).

Том `ReadWriteOnce`, поэтому обе реплики должны попасть на один узел (проверяется на одноузловом кластере).

## Развёртывание

```bash
kubectl create namespace hw2
kubectl config set-context --current --namespace=hw2
kubectl apply -f k8s/
kubectl wait --for=condition=complete job/model-download --timeout=180s
kubectl rollout status deployment/inference --timeout=180s
kubectl get pods,svc,pvc,hpa
```

## Запрос изнутри кластера (по DNS)

```bash
kubectl run client --rm -i --restart=Never --image=curlimages/curl:8.11.1 --command -- \
  curl -s http://inference:8080/v2/models/mnist
```

## Запрос через port-forward

В первом терминале: `kubectl port-forward svc/inference 8080:8080`. Во втором:

```bash
curl -s localhost:8080/v2
curl -s localhost:8080/v2/models/mnist
curl -s -X POST localhost:8080/v2/models/mnist/infer -d @examples/infer-request.json
```

## Смена имени модели

```bash
kubectl patch configmap inference-config --type merge -p '{"data":{"MODEL_NAME":"digits"}}'
kubectl rollout restart deployment/inference
kubectl rollout status deployment/inference
```

Теперь модель доступна по `/v2/models/digits`. Вернуть: `kubectl apply -f k8s/configmap.yaml` и снова restart.

## Пересоздание реплики без повторной загрузки

```bash
kubectl delete pod -l app=inference
kubectl rollout status deployment/inference
kubectl get job model-download      # по-прежнему 1/1
```

## Обновление и откат

```bash
kubectl set image deployment/inference inference=ghcr.io/gadgit1/hw1-oip-mnist:1.2.0
kubectl rollout status deployment/inference    # /v2 покажет version 1.2.0
kubectl rollout undo deployment/inference
kubectl rollout status deployment/inference    # снова 1.1.0
```

После смены версии перезапустите port-forward: он привязан к старому Pod.

## HPA

```bash
kubectl apply -f loadtest/k8s-load.yaml
kubectl get hpa inference -w        # реплик станет 3
kubectl delete -f loadtest/k8s-load.yaml
kubectl get hpa inference -w        # вернётся 2
```

## Признаки из базы

Параметр `entity_id` берёт из Redis 10 поправок к логитам. Для `user-1` при старте записано +100 для цифры 3.

```bash
curl -s -X POST localhost:8080/v2/models/mnist/infer -d @examples/infer-request-features.json
kubectl exec deploy/features -- sh -c \
  'redis-cli --user "$DB_USER" --pass "$DB_PASSWORD" set features:user-1 0,0,0,0,0,0,0,100,0,0'
curl -s -X POST localhost:8080/v2/models/mnist/infer -d @examples/infer-request-features.json
```

В первом ответе максимальный выход у цифры 3, во втором у цифры 7.

## Удаление

```bash
kubectl delete namespace hw2
```
