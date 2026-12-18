#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline self-test wrapper for the Track 2 TPU loopback frontend guards.

Imports ``eg_tpu_fe`` from ``tpu/`` and runs the unit guards plus the live loopback
HTTP integration test with the deterministic mock backend. No TPU or JAX is required.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tpu"))

from eg_tpu_fe import run_self_test  # noqa: E402


def main() -> int:
    report = run_self_test()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
