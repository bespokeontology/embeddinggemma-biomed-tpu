# SPDX-License-Identifier: Apache-2.0
# Track 2 — EmbeddingGemma-Biomed TPU: host C++17 builds, offline verification, and test targets.
# `make` and `make test` never provision a TPU, never run an accelerator binary, and never
# touch the network. The only network-capable helper is bin_net/eg_hf_pull (built by `make net`).
# Source-only tree: bin/, bin_net/, and __pycache__/ are build artifacts (see `make clean`).

CXX ?= g++
PY  ?= PYTHONDONTWRITEBYTECODE=1 python3

# Reproducible-build timestamp pin (SHA-256(Build_1) == SHA-256(Build_2) for host tools).
export SOURCE_DATE_EPOCH := 1765152000
export PYTHONDONTWRITEBYTECODE := 1

PREFIX_MAP := -ffile-prefix-map=$(CURDIR)=. -fmacro-prefix-map=$(CURDIR)=.
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror -fPIE $(PREFIX_MAP)
PIE_LD   := -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Wl,--build-id=sha1

BIN     := bin
BIN_NET := bin_net

.PHONY: all host net test test-cpp test-py verify-notebook verify-offline clean

all: host net

host: $(BIN)/eg_sc_parity_test

net: $(BIN_NET)/eg_hf_pull

$(BIN) $(BIN_NET):
	@mkdir -p $@

# Offline serializer parity test (network-free; linked only against libstdc++/libc/pthread).
$(BIN)/eg_sc_parity_test: src/eg_sc_parity_test.cpp src/eg_sc_canonical_serializer.cpp src/eg_sc_canonical_serializer.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc src/eg_sc_parity_test.cpp src/eg_sc_canonical_serializer.cpp -o $@ $(PIE_LD) -pthread

# Network helper: built into bin_net/, never into bin/. Uses the curl binary via popen only.
$(BIN_NET)/eg_hf_pull: src/eg_hf_pull.cpp | $(BIN_NET)
	$(CXX) $(CXXFLAGS) -pthread src/eg_hf_pull.cpp -o $@ $(PIE_LD)

test: test-cpp test-py

test-cpp: $(BIN)/eg_sc_parity_test
	$(BIN)/eg_sc_parity_test --canonical-genes fixtures/canonical_genes.tsv

test-py:
	$(PY) tpu/tests/eg_ast_check.py
	$(PY) tpu/tests/eg_tpu_fe_selftest.py
	$(PY) tpu/eg_pallas_v6e.py --self-test-offline
	$(PY) tpu/eg_tpu_engine.py --self-test-offline
	@$(PY) -c "import json; nb=json.load(open('notebooks/embeddinggemma_biomed_tpu_colab.ipynb')); assert nb['nbformat']==4 and sum(c['cell_type']=='code' for c in nb['cells'])==3; print('[NOTEBOOK] JSON parse OK: 3 code cells')"

verify-notebook:
	@$(PY) tpu/tests/eg_ast_check.py

# Optional deep offline verification (hashes the real checkpoint, runs C++/Python tests,
# optionally compares dequantized weights against local GGUF mirrors). Not run by `make test`.
# Example:
#   EG_CHECKPOINT=embeddinggemma-biomed-wht128-hlut4-q8.safetensors \
#   EG_GGUF_TEXT=embeddinggemma-biomed-BF16.gguf EG_GGUF_MMPROJ=mmproj-embeddinggemma-biomed-BF16.gguf \
#   make verify-offline
verify-offline: test net
	@test -n "$${EG_CHECKPOINT:-}" || (echo "set EG_CHECKPOINT to the WHT128-HLUT4 safetensors path" >&2; exit 2)
	$(PY) tpu/tests/eg_offline_verify.py \
	  --checkpoint "$${EG_CHECKPOINT}" \
	  --canonical-genes fixtures/canonical_genes.tsv \
	  $(if $${EG_GGUF_TEXT:-},--gguf-text "$${EG_GGUF_TEXT}",) \
	  $(if $${EG_GGUF_MMPROJ:-},--gguf-mmproj "$${EG_GGUF_MMPROJ}",) \
	  $(if $${EG_HF_PULL_RECEIPT:-},--hf-pull-receipt "$${EG_HF_PULL_RECEIPT}",) \
	  --receipt receipts/offline_verification_receipt.json

clean:
	rm -rf $(BIN) $(BIN_NET) build
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
