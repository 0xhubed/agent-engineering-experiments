#!/usr/bin/env bash
# Run one GPU stage script in the project image: run_dgx.sh SCRIPT [ARGS...]
#   e.g. scripts/run_dgx.sh scripts/14_capture.py --jlens outputs/lenses/jlens.pt
# Foreground by default (the container is removed when it ends). For anything longer than a few minutes set
# DETACH=ep-<stage>: the container runs on without this shell or its ssh connection, keeps its log and exit
# code, and stays until the next run of the same name removes it.
# Guards (from the Jacobian project's wrappers): no other container running (and refuse when
# `docker ps` itself fails), >= 100 GiB available unified memory (read from $MEMINFO, default
# /proc/meminfo). The container runs as the calling user (--user uid:gid), so outputs are not
# root-owned. IMAGE defaults to the project image (docker/Dockerfile). HF_HOME (default
# ~/.cache/huggingface) is mounted at /hf-home; the container never downloads (HF_HUB_OFFLINE=1).
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: [DETACH=ep-NAME] $0 SCRIPT [ARGS...]" >&2
  exit 2
fi

IMAGE="${IMAGE:-error-probes:gpu}"
DETACH="${DETACH:-}"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HF_HOME_HOST="${HF_HOME:-${HOME}/.cache/huggingface}"

if [[ -n "${DETACH}" && ! "${DETACH}" =~ ^ep-[a-z0-9-]+$ ]]; then
  echo "DETACH must be a container name of ours: ep-<stage>, not ${DETACH}" >&2
  exit 2
fi

if ! running="$(docker ps --format '{{.Names}}')"; then
  echo "docker ps failed; refusing to run without knowing which containers are active." >&2
  exit 1
fi
if [[ -n "${running}" ]]; then
  echo "Refusing to run while another Docker container is active:" >&2
  docker ps --format '  {{.Names}}  {{.Status}}' >&2 || true
  exit 1
fi

available_kib="$(awk '/MemAvailable:/ {print $2}' "${MEMINFO:-/proc/meminfo}")"
if [[ -z "${available_kib}" || "${available_kib}" -lt 104857600 ]]; then
  echo "At least 100 GiB of available unified memory is required." >&2
  free -h >&2
  exit 1
fi

mkdir -p "${PROJECT_DIR}/outputs"

if [[ -n "${DETACH}" ]]; then
  if docker ps -a --format '{{.Names}}' | grep -qx "${DETACH}"; then
    docker rm "${DETACH}" >/dev/null  # the finished run of the same name; without -f a running one is kept
  fi
  mode=(-d --name "${DETACH}")
else
  mode=(--rm)
fi

docker run "${mode[@]}" --gpus all \
  --user "$(id -u):$(id -g)" \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --volume "${PROJECT_DIR}:/workspace/error-probes" \
  --volume "${HF_HOME_HOST}:/hf-home" \
  --env HF_HOME=/hf-home \
  --env HF_HUB_OFFLINE=1 \
  --env HOME=/tmp \
  --env PYTHONPATH=/workspace/error-probes/src \
  --workdir /workspace/error-probes \
  "${IMAGE}" \
  python "$@"

if [[ -n "${DETACH}" ]]; then
  echo "follow:         docker logs -f ${DETACH}"
  echo "wait, exit code: docker wait ${DETACH}"
fi
