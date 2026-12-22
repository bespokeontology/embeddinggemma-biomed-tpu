#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Ephemeral Cloud TPU runner for the EmbeddingGemma-Biomed TPU repository.
#
# Exact target flags:
#   v5litepod-1 : --accelerator-type=v5litepod-1 --version=v2-alpha-tpuv5-lite --zone=us-east5-a
#   v6e-1       : --accelerator-type=v6e-1       --version=v2-alpha-tpuv6e      --zone=us-east5-a
#   v6e-8       : --accelerator-type=v6e-8       --version=v2-alpha-tpuv6e      --zone=us-east5-a
#
# The VM is always deleted on exit (trap EXIT INT TERM) with --quiet, and any queued
# resource of the same name is force-deleted, so no idle TPU capacity is left burning.
# This script is never invoked by `make` or `make test`.
set -euo pipefail

TPU_TYPE="${1:-v6e-1}"
ZONES="${2:-}"
OUT_DIR="${3:-receipts/live}"
SPOT_FLAG="${4:-}"
VM_NAME="${EG_TPU_VM_NAME:-embeddinggemma-biomed-tpu}"
REPO_LOCAL="${EG_TPU_REPO_LOCAL:-.}"

case "$TPU_TYPE" in
  v5litepod-*) RUNTIME_VER="v2-alpha-tpuv5-lite"; DEFAULT_ZONES="us-east5-a us-west4-a europe-west4-a" ;;
  v6e-*)       RUNTIME_VER="v2-alpha-tpuv6e";     DEFAULT_ZONES="us-east5-a us-east5-b europe-west4-a" ;;
  *) echo "[EG-TPU] unsupported TPU type: $TPU_TYPE (expected v5litepod-1, v6e-1, or v6e-8)" >&2; exit 2 ;;
esac
if [[ -z "$ZONES" ]]; then ZONES="$DEFAULT_ZONES"; fi

CREATED_ZONE=""
cleanup() {
  if [[ -n "$CREATED_ZONE" ]]; then
    echo "[EG-TPU] deleting ephemeral VM $VM_NAME in $CREATED_ZONE (0 idle TPU resources)"
    gcloud compute tpus tpu-vm delete "$VM_NAME" --zone="$CREATED_ZONE" --quiet || true
    gcloud compute tpus queued-resources delete "$VM_NAME" --zone="$CREATED_ZONE" --quiet --force || true
  fi
}
trap cleanup EXIT INT TERM

for z in $ZONES; do
  echo "[EG-TPU] creating $TPU_TYPE in $z ($RUNTIME_VER ${SPOT_FLAG:-on-demand})"
  CREATE_ARGS=("$VM_NAME" "--zone=$z" "--accelerator-type=$TPU_TYPE" "--version=$RUNTIME_VER" "--quiet")
  if [[ "$SPOT_FLAG" == "--spot" ]]; then CREATE_ARGS+=(--spot); fi
  if gcloud compute tpus tpu-vm create "${CREATE_ARGS[@]}"; then
    CREATED_ZONE="$z"
    break
  fi
  echo "[EG-TPU] zone $z unavailable, trying next"
done
if [[ -z "$CREATED_ZONE" ]]; then
  echo "[EG-TPU] ERROR: could not provision $TPU_TYPE in any zone" >&2
  exit 1
fi

echo "[EG-TPU] staging source-only repository to /dev/shm/eg_tpu_code on $VM_NAME"
gcloud compute tpus tpu-vm ssh "$VM_NAME" --zone="$CREATED_ZONE" --command="mkdir -p /dev/shm/eg_tpu_code /dev/shm/embeddinggemma_biomed"
gcloud compute tpus tpu-vm scp --zone="$CREATED_ZONE" --recurse \
  "$REPO_LOCAL/Makefile" "$REPO_LOCAL/src" "$REPO_LOCAL/tpu" "$REPO_LOCAL/tests" \
  "$REPO_LOCAL/fixtures" "$REPO_LOCAL/notebooks" "$REPO_LOCAL/scripts" \
  "$VM_NAME:/dev/shm/eg_tpu_code/"

echo "[EG-TPU] building host tools, streaming checkpoint to /dev/shm, running smoke encode"
gcloud compute tpus tpu-vm ssh "$VM_NAME" --zone="$CREATED_ZONE" --command="set -euo pipefail
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1
cd /dev/shm/eg_tpu_code
make bin/eg_sc_parity_test bin_net/eg_hf_pull
bin/eg_sc_parity_test --canonical-genes fixtures/canonical_genes.tsv
python3 tpu/tests/eg_ast_check.py
python3 tpu/tests/eg_tpu_fe_selftest.py
python3 - <<'PY'
import importlib.util, subprocess, sys
if importlib.util.find_spec('jax') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'jax[tpu]',
        '-f', 'https://storage.googleapis.com/jax-releases/libtpu_releases.html'])
PY
bin_net/eg_hf_pull --shm-dir /dev/shm/embeddinggemma_biomed --range-mib 32 --workers 8 \
  --json-out /dev/shm/embeddinggemma_biomed/hf_pull_receipt.json
python3 tpu/eg_pallas_v6e.py --self-test-offline --json-out /dev/shm/embeddinggemma_biomed/pallas_selftest.json
python3 tpu/eg_tpu_engine.py --self-test-offline \
  --checkpoint /dev/shm/embeddinggemma_biomed/embeddinggemma-biomed-wht128-hlut4-q8.safetensors \
  --receipt /dev/shm/embeddinggemma_biomed/engine_selftest.json
python3 tpu/eg_tpu_engine.py --checkpoint /dev/shm/embeddinggemma_biomed/embeddinggemma-biomed-wht128-hlut4-q8.safetensors \
  --smoke --batch-per-chip 4 --seq-len 64 \
  --receipt /dev/shm/embeddinggemma_biomed/tpu_engine_smoke_receipt.json
"

mkdir -p "$OUT_DIR"
gcloud compute tpus tpu-vm scp --zone="$CREATED_ZONE" \
  "$VM_NAME:/dev/shm/embeddinggemma_biomed/tpu_engine_smoke_receipt.json" \
  "$OUT_DIR/tpu_engine_smoke_receipt.json"
gcloud compute tpus tpu-vm scp --zone="$CREATED_ZONE" \
  "$VM_NAME:/dev/shm/embeddinggemma_biomed/hf_pull_receipt.json" \
  "$OUT_DIR/hf_pull_receipt.json"
gcloud compute tpus tpu-vm scp --zone="$CREATED_ZONE" \
  "$VM_NAME:/dev/shm/embeddinggemma_biomed/pallas_selftest.json" \
  "$OUT_DIR/pallas_selftest.json"
gcloud compute tpus tpu-vm scp --zone="$CREATED_ZONE" \
  "$VM_NAME:/dev/shm/embeddinggemma_biomed/engine_selftest.json" \
  "$OUT_DIR/engine_selftest.json"
echo "[EG-TPU] receipts saved to $OUT_DIR; trap will delete $VM_NAME in $CREATED_ZONE"
