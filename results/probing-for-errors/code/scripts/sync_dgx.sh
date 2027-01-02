#!/usr/bin/env bash
# Move code and outputs between this checkout and the GPU host. Nothing is ever deleted on either side.
#   sync_dgx.sh push            tracked files, and CODE_COMMIT with the last commit that changed CODE_PATHS (the stage
#                               stamps record it, as runtime.code_commit() does here). Refuses uncommitted changes,
#                               and after the freeze any change to CODE_PATHS against the CODE_COMMIT named in the
#                               pre-registration.
#   sync_dgx.sh put PATH...     files or directories under outputs/ to the host
#   sync_dgx.sh get PATH...     the same from the host, without activations/ (23 GB, only used there)
# DGX_HOST and DGX_DIR override the destination.
set -euo pipefail

HOST="${DGX_HOST:-daniel@hubed-dgx}"
DIR="${DGX_DIR:-projects/error-probes}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CODE_PATHS=(src scripts configs docker data/frozen data/jlens)
export RSYNC_RSH="ssh -o ConnectTimeout=20 -o ServerAliveInterval=5"

send() {  # the link to the host drops for a few seconds now and then
  local k
  for k in 1 2 3 4; do
    if rsync -a --partial "$@"; then return 0; fi
    if [[ "${k}" -lt 4 ]]; then sleep 10; fi
  done
  echo "rsync failed four times" >&2
  return 1
}

mode="${1:-}"
[[ $# -gt 0 ]] && shift
case "${mode}" in
  push)
    if [[ -n "$(git status --porcelain)" ]]; then
      echo "uncommitted changes; commit them first:" >&2
      git status --short >&2
      exit 1
    fi
    if grep -q '^\*\*Status: FROZEN' docs/preregistration.md; then
      frozen="$(sed -n 's/^CODE_COMMIT: *\([0-9a-f]\{40\}\) *$/\1/p' docs/preregistration.md)"
      if [[ -z "${frozen}" ]] || ! git cat-file -e "${frozen}^{commit}" 2>/dev/null; then
        echo "the pre-registration is frozen but its CODE_COMMIT line names no commit of this repository" >&2
        exit 1
      fi
      changed="$(git diff --name-only "${frozen}" HEAD -- "${CODE_PATHS[@]}")"
      if [[ -n "${changed}" ]]; then
        echo "changed since the frozen CODE_COMMIT ${frozen}: a deviation, stop and record it" >&2
        echo "${changed}" >&2
        exit 1
      fi
    fi
    tmp="$(mktemp -d)"
    trap 'rm -r "${tmp}"' EXIT
    git ls-files > "${tmp}/files"
    git rev-list -1 HEAD -- "${CODE_PATHS[@]}" > "${tmp}/CODE_COMMIT"
    ssh -o ConnectTimeout=20 "${HOST}" "mkdir -p ${DIR}/outputs"
    send --files-from="${tmp}/files" ./ "${HOST}:${DIR}/"
    send "${tmp}/CODE_COMMIT" "${HOST}:${DIR}/"
    echo "pushed $(cat "${tmp}/CODE_COMMIT") to ${HOST}:${DIR}" ;;
  put | get)
    if [[ $# -lt 1 ]]; then echo "usage: $0 ${mode} PATH..." >&2; exit 2; fi
    for p in "$@"; do
      if [[ "${p}" != outputs/* || "/${p}/" == */../* ]]; then
        echo "only paths under outputs/ are moved, not ${p}" >&2
        exit 2
      fi
    done
    for p in "$@"; do
      p="${p%/}"
      parent="$(dirname "${p}")"
      if [[ "${mode}" == put ]]; then
        ssh -o ConnectTimeout=20 "${HOST}" "mkdir -p '${DIR}/${parent}'"
        send "${p}" "${HOST}:${DIR}/${parent}/"
      else
        mkdir -p "${parent}"
        send --exclude=activations/ "${HOST}:${DIR}/${p}" "${parent}/"
      fi
    done ;;
  *) echo "usage: $0 push | put PATH... | get PATH..." >&2; exit 2 ;;
esac
