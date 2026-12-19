#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Mandatory Cloud TPU teardown helper: delete the named TPU VM and any queued resource
# with the same name in every candidate zone, using --quiet. Safe to run repeatedly.
#
# Usage: bash scripts/teardown_tpu.sh [VM_NAME] [ZONE ...]
# Defaults: VM_NAME=embeddinggemma-biomed-tpu; zones us-east5-a us-east5-b europe-west4-a us-west4-a
set -uo pipefail

VM_NAME="${1:-embeddinggemma-biomed-tpu}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -gt 0 ]]; then ZONES="$*"; else ZONES="us-east5-a us-east5-b europe-west4-a us-west4-a"; fi

if ! command -v gcloud >/dev/null 2>&1; then
  echo "[EG-TPU-TEARDOWN] gcloud not installed; no Cloud TPU resources can be managed from this host"
  exit 0
fi

for z in $ZONES; do
  echo "[EG-TPU-TEARDOWN] deleting TPU VM $VM_NAME in $z"
  gcloud compute tpus tpu-vm delete "$VM_NAME" --zone="$z" --quiet || true
  echo "[EG-TPU-TEARDOWN] deleting queued resource $VM_NAME in $z"
  gcloud compute tpus queued-resources delete "$VM_NAME" --zone="$z" --quiet --force || true
done
echo "[EG-TPU-TEARDOWN] done; verify with: gcloud compute tpus tpu-vm list --zone=<zone>"
