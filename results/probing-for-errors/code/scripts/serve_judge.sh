#!/usr/bin/env bash
# The judge server on the GPU host: serve_judge.sh start | stop
# One container, ep-judge, with an OpenAI-compatible API on port 8000. Model, revision and served name are those of
# configs/judge.json and configs/llm_judge.json. No speculative decoding and no reasoning parser: replies are 1-8
# tokens, and the LLM-judge baseline needs the log-probabilities of the first one. No restart policy: when it is
# down, it stays down. `start` returns once the model is served.
set -euo pipefail

NAME=ep-judge
IMAGE="vllm/vllm-openai@sha256:541e0e475418de6178b45c0d9ef420fb6be79bf43130a4d552cb668e425f4d27"  # tag qwen38-arm64-cu130
HF_HOME_HOST="${HF_HOME:-${HOME}/.cache/huggingface}"

case "${1:-}" in
  stop)
    docker stop "${NAME}"
    docker rm "${NAME}"
    exit 0 ;;
  start) ;;
  *) echo "usage: $0 start|stop" >&2; exit 2 ;;
esac

if ! running="$(docker ps --format '{{.Names}}')"; then
  echo "docker ps failed; refusing to start without knowing which containers are active." >&2
  exit 1
fi
if [[ -n "${running}" ]]; then
  echo "Refusing to start while another Docker container is active: ${running}" >&2
  exit 1
fi
if docker ps -a --format '{{.Names}}' | grep -qx "${NAME}"; then
  docker rm "${NAME}" >/dev/null
fi

docker run -d --name "${NAME}" --gpus all --ipc host -p 8000:8000 \
  --volume "${HF_HOME_HOST}:/root/.cache/huggingface" \
  --env HF_HUB_OFFLINE=1 \
  --entrypoint python3 "${IMAGE}" -m vllm.entrypoints.openai.api_server --host 0.0.0.0 --port 8000 \
  --model unsloth/Qwen3.8-27B-NVFP4 \
  --revision 7d6f8d4d72f56b92b3cdbf22f156b90e1bab0108 \
  --served-model-name qwen3.8-27b \
  --max-model-len 8192 --max-num-seqs 16 --gpu-memory-utilization 0.5 --seed 0 --max-logprobs 20

for _ in $(seq 180); do
  if curl -sf -o /dev/null http://localhost:8000/v1/models; then
    echo "${NAME} is serving on port 8000"
    exit 0
  fi
  if [[ "$(docker inspect -f '{{.State.Status}}' "${NAME}" 2>/dev/null)" == exited ]]; then
    break
  fi
  sleep 5
done
echo "${NAME} did not start serving; its last log lines:" >&2
docker logs --tail 40 "${NAME}" >&2
exit 1
