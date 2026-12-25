#!/usr/bin/env bash
# Install the whole chart on a throwaway cluster, and check that KEDA adds model servers when calls
# wait and removes them afterwards.
#
# Needs docker, kind, kubectl and helm, 6 GB of memory and 8 GB of disk, but no GPU. The model
# servers are stand-ins (see `vllm`), so this tests the chart and not the answers.
#   docker compose build api && bash deploy/kind/test.sh
#   kind delete cluster --name authpilot
set -euo pipefail
cd "$(dirname "$0")/../.."
export MSYS_NO_PATHCONV=1 # for Git Bash on Windows
root=$(pwd -W 2>/dev/null || pwd)
export KUBECONFIG="$root/data/kind.kubeconfig" # leaves your own configuration alone
node_image=kindest/node:v1.34.11@sha256:44e222ee2132dab25ff87301682f89eb82c7880ea3a1bf543bfe9708fd08d67d
keda=2.21.2

docker build -q -t fake-vllm:test deploy/kind
docker tag autopilot-api:latest autopilot-api:test # Kubernetes would try to download `latest`
kind get clusters 2>/dev/null | grep -qx authpilot || kind create cluster --name authpilot --image "$node_image"
node=authpilot-control-plane
for image in fake-vllm:test autopilot-api:test; do
  # `kind load` would write a copy to the disk first.
  docker save "$image" | docker exec -i "$node" ctr --namespace=k8s.io images import -
done

kubectl apply -f deploy/kind/cluster.yaml
kubectl apply --server-side -f "https://github.com/kedacore/keda/releases/download/v$keda/keda-$keda.yaml"
# Pretend that the node has graphics cards, because the chart asks for one per model server.
kubectl patch node "$node" --subresource=status --type=json \
  -p '[{"op": "add", "path": "/status/capacity/nvidia.com~1gpu", "value": "8"}]'
kubectl -n keda rollout status deploy/keda-operator deploy/keda-metrics-apiserver --timeout 5m
kubectl create secret generic authpilot --from-literal=gateway-key=sk-test --from-literal=db-password=test \
  --dry-run=client -o yaml | kubectl apply -f -
helm upgrade --install ap deploy/helm/authpilot -f deploy/kind/values.yaml --wait --timeout 15m
kubectl get pods,scaledobjects
# All parts have started. The rest does not need these two, and a laptop is short of memory.
kubectl scale deploy/ap-gateway deploy/ap-fhir --replicas=0

# Prompts hold patient data, so a pod from outside the stack must not reach a model server.
url=http://ap-vllm-small:8000
kubectl delete pod stranger --ignore-not-found
if kubectl run stranger --image=fake-vllm:test --restart=Never --rm --attach --quiet -- \
  python -c "import urllib.request; urllib.request.urlopen('$url/health', timeout=5)" >/dev/null 2>&1; then
  echo "A stranger can reach the model server" && exit 1
fi
echo "A stranger cannot reach the model server"

# Waits until the small model has this many servers that answer.
servers() {
  for _ in $(seq 120); do
    now=$(kubectl get deployment ap-vllm-small -o 'jsonpath={.status.readyReplicas}')
    [ "$now" = "$1" ] && echo "$((SECONDS - started)) s: $1 server(s)" && return
    sleep 2
  done
  echo "Still $now server(s), expected $1" && kubectl describe hpa keda-hpa-ap-vllm-small && exit 1
}

started=$SECONDS
servers 1
echo "12 callers for 90 seconds"
kubectl exec deploy/ap-api -- python -c "
import threading, time, urllib.request
end = time.time() + 90
def call():
    while time.time() < end:
        urllib.request.urlopen('$url/v1/chat/completions', data=b'{}').read()
for _ in range(12):
    threading.Thread(target=call).start()
" &
load=$!
servers 3
wait $load
echo "$((SECONDS - started)) s: the callers have stopped"
servers 1
