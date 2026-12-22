# Track 2 Audit Pack Applicability (Google Cloud TPU and Free Colab)

This file describes how the synced `iso-audit-pack/` from the Track 1 bare-metal repository applies to the Track 2 TPU and Colab repository. The audit pack itself is synced by the release lead. Track 2 ships only this applicability note under `iso-audit-pack/` and does not duplicate or fork the pack.

## Scope and Shared Boundary

The synced pack contains the 22-standard ISO, IEC, AAMI, FDA QMSR, and NIST crosswalk, the 17-gate California statutory verifier, the Executive Order 14363 Genesis Mission mapping, the 4-item Minimal-SOUP CycloneDX 1.5 SBOM, the Sub-ISA invariant gates, the Tensor Merkle SHA-512 receipt, and the standardized 29,792 B NIST FIPS 205 SLH-DSA-SHA2-256s signature over the SHA512SUMS manifest. Those artifacts describe the shared software-layer controls and the zero-egress boundary. They do not certify a deploying facility, a clinical workflow, or a medical device.

## Track 2 Mapping

| Audit Pack Control | Track 2 Implementation | Track 2 Evidence |
| :--- | :--- | :--- |
| Zero-egress runtime boundary | Loopback-only frontend on `127.0.0.1:8058`; TPU engine uses HBM and `/dev/shm` only | `tpu/eg_tpu_fe.py` health payload, offline self-test |
| Outbound network isolation | Only `bin_net/eg_hf_pull` performs outbound HTTP Range reads; offline tools stay in `bin/` | `NOTICE`, `Makefile` targets `host` and `net` |
| Telemetry and cache hygiene | `HF_HUB_DISABLE_TELEMETRY=1`; `hf_cache_dir_created=false` | `receipts/offline_verification_receipt.json`, live HF pull receipt |
| Bounded body and validation guards | 8 MiB embed and 512 MiB ingest ceilings for Content-Length and cumulative chunked bodies; HTTP 413; structured HTTP 400 for `seq_len > 8192`, empty input, and 128d MRL | `tests/eg_tpu_fe_selftest.py` (25 checks) |
| Opt-in California statutory headers | `--ca-statutory-headers` defaults to false; six X-CA and EO 14363 headers when enabled | FE self-test opt-in server case |
| Trained Matryoshka filtration | `{768, 512, 256}` with post-slice FP64 L2 normalization; 128d rejected fail-closed | `tpu/eg_pallas_v6e.py` offline self-test, FE 400 case |
| Deterministic provenance | SHA-512 and SHA-256 over source files and checkpoint; standardized FIPS 205 signature applies at the synced pack level | `receipts/offline_verification_receipt.json` |
| Ephemeral resource hygiene | Teardown commands for the TPU VM and queued resources run on exit, with zero idle resources intended | `scripts/run_tpu_v6e.sh`, `scripts/teardown_tpu.sh`, notebook final cell |
| No fabricated silicon measurements | Offline receipt records CPU checks only; live TPU receipts are emitted only by an actual TPU run | `receipts/offline_verification_receipt.json` scope field |

## Evidence Classes

Offline evidence in this repository is limited to host CPU checks: C++17 builds, serializer parity against the 18,080-gene canonical table, Python AST and notebook JSON parsing, NumPy WHT128 and dequantization checks, deterministic guard tests, and byte accounting from the real safetensors header. The offline receipt explicitly labels `silicon_measured: false`.

Live TPU evidence is produced only by `scripts/run_tpu_v6e.sh` on an ephemeral Cloud TPU VM or by the notebook on an attached TPU runtime. Live receipts must state the device kind, device count, JAX version, batch shape, shell norm error, and the zero ICI weight traffic accounting. Any live run must end with the mandatory teardown commands so that no TPU VM or queued resource remains allocated.

## Synced Pack Handling

The release lead syncs the audit pack from the Track 1 repository and verifies its SHA512SUMS manifest and SLH-DSA signature at release time. Track 2 files must not be mixed into the pack manifest without a fresh signature. The Track 2 source tree contains no weights, no `.pyc` files, no compiled binaries, and no absolute host paths. Paths in this note and in Track 2 receipts are repository-relative or runtime paths under `/dev/shm`.
