#!/usr/bin/env bash
set -euo pipefail

# Build and execute the System 1 ADR classifier inside a hardened isolated Docker container.
IMAGE_TAG="${IMAGE_TAG:-adr-model:0.2.0}"
CACHE_VOLUME="${CACHE_VOLUME:-adr_model_hf_cache}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARTIFACTS_DIR="${REPO_DIR}/artifacts"

mkdir -p "${ARTIFACTS_DIR}"

echo "[1/3] Building isolated container image ${IMAGE_TAG}..."
docker build -t "${IMAGE_TAG}" "${REPO_DIR}"

echo "[2/3] Running pytest verification suite inside isolated container..."
docker run --rm \
  --read-only \
  --cap-drop=ALL \
  --security-opt=no-new-privileges \
  --pids-limit=256 \
  --memory=6g \
  --tmpfs /tmp:rw,noexec,nosuid,size=512m \
  -v "${CACHE_VOLUME}:/cache/huggingface" \
  --entrypoint pytest \
  "${IMAGE_TAG}" -q

echo "[3/3] Executing initial System 1 ADR pipeline run inside isolated container..."
docker run --rm \
  --read-only \
  --cap-drop=ALL \
  --security-opt=no-new-privileges \
  --pids-limit=256 \
  --memory=6g \
  --tmpfs /tmp:rw,noexec,nosuid,size=512m \
  -v "${CACHE_VOLUME}:/cache/huggingface" \
  -v "${ARTIFACTS_DIR}:/artifacts" \
  "${IMAGE_TAG}" \
  run-initial \
  --repo-root /app \
  --manifest /app/data/verified_adr_manifest.json \
  --output-dir /artifacts/initial-run \
  "$@"
