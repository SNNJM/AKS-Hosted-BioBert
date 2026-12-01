# CPU BioBERT AKS POC

Independent private BioBERT embeddings endpoint. This is **not yet a drop-in replacement** for the Smart Detailing W1 HF `feature_extraction` client; review its exact pooling and feature-extraction response shape before integration. HF feature extraction can return token-level vectors; this API returns pooled vectors.

## Build in WSL

```bash
cd ~/biobert-aks-poc && sudo docker build -t smartpharma.azurecr.io/smart-detailing-biobert:local-poc1 .
az acr login --name smartpharma --expose-token --query accessToken -o tsv | sudo docker login smartpharma.azurecr.io --username 00000000-0000-0000-0000-000000000000 --password-stdin
sudo docker push smartpharma.azurecr.io/smart-detailing-biobert:local-poc1
kubectl apply -f ~/biobert-aks-poc/biobert-aks.yaml
kubectl rollout status deployment/smart-detailing-biobert-local -n smart-detailing-dev --timeout=300s
kubectl get pods,svc -n smart-detailing-dev
kubectl logs -n smart-detailing-dev deployment/smart-detailing-biobert-local --tail=100
kubectl port-forward -n smart-detailing-dev service/biobert-service 8000:8000
```

In another terminal:

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS -X POST http://127.0.0.1:8000/embed -H 'Content-Type: application/json' -d '{"text":"A clinical study reports improved efficacy."}' | python3 -c 'import sys,json; d=json.load(sys.stdin); print("model:",d["model"],"dimensions:",d["dimensions"],"pooling:",d["pooling"])'
```

Internal endpoint: `http://biobert-service.smart-detailing-dev.svc.cluster.local:8000/embed`

The Docker build pulls the model from Hugging Face once. Runtime inference uses only bundled weights. Do not expose this service publicly without authentication and policy review.
