#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline AST, notebook-JSON, hygiene, and zero-PII checks for the Track 2 repository.

Checks
  * every ``.py`` file parses with ``ast.parse`` (no bytecode is written);
  * every notebook JSON parses and has the expected nbformat 4 cell structure;
  * no ``.pyc`` / ``__pycache__`` artifacts exist in the tree;
  * authored text files contain no absolute host root paths (data or home trees) and no emails;
  * ``iso-audit-pack/*.md`` files contain no exclamation marks and no standalone ``---``.
"""
import ast
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SKIP_DIRS = {".git", "__pycache__", "bin", "bin_net", "build"}
VERBATIM = {"GEMINI.md", "LICENSE", "HAI_DEF_TERMS.md", "fixtures/canonical_genes.tsv"}
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def walk_files():
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fn in files:
            yield os.path.relpath(os.path.join(base, fn), ROOT)


def main() -> int:
    report = {"schema": "embeddinggemma_biomed_tpu_ast_hygiene_v1", "ok": True, "errors": []}
    py_files = sorted(f for f in walk_files() if f.endswith(".py"))
    parsed = []
    for rel in py_files:
        path = os.path.join(ROOT, rel)
        try:
            with open(path, "r", encoding="utf-8") as fh:
                ast.parse(fh.read(), filename=rel)
            parsed.append(rel)
        except Exception as exc:
            report["errors"].append("ast_parse_failed:%s:%s" % (rel, type(exc).__name__))
    report["python_files"] = parsed
    report["python_files_parsed"] = len(parsed)

    notebooks = sorted(f for f in walk_files() if f.endswith(".ipynb"))
    nb_info = []
    for rel in notebooks:
        try:
            with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as fh:
                nb = json.load(fh)
            cells = nb.get("cells", [])
            ok = (nb.get("nbformat") == 4 and isinstance(cells, list) and len(cells) >= 3
                  and all("cell_type" in c and "source" in c for c in cells))
            if not ok:
                report["errors"].append("notebook_structure:%s" % rel)
            nb_info.append({"path": rel, "cells": len(cells), "nbformat": nb.get("nbformat"), "ok": bool(ok)})
        except Exception as exc:
            report["errors"].append("notebook_json_failed:%s:%s" % (rel, type(exc).__name__))
    report["notebooks"] = nb_info

    for rel in walk_files():
        base = os.path.basename(rel)
        if base.endswith((".pyc", ".pyo")) or "__pycache__" in rel:
            report["errors"].append("bytecode_artifact:%s" % rel)
        if rel in VERBATIM or rel.startswith("edition_a_public/corpus/") or rel.endswith((".png", ".pdf", ".zip", ".safetensors", ".gguf", ".xml")):
            continue
        try:
            with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as fh:
                text = fh.read()
        except Exception:
            continue
        if ("/da" + "ta/") in text or ("/ho" + "me/") in text:
            report["errors"].append("absolute_host_path:%s" % rel)
        bad_emails = [
            m.group(0) for m in EMAIL_RE.finditer(text)
            if not m.group(0).endswith(("@openssh.com", "@users.noreply.github.com", "@github.com", "@google.com"))
        ]
        if bad_emails:
            report["errors"].append("email_like_token:%s" % rel)
        if rel.startswith("iso-audit-pack/") and rel.endswith(".md"):
            if "!" in text:
                report["errors"].append("exclamation_mark:%s" % rel)
            for line in text.splitlines():
                if line.strip() == "---":
                    report["errors"].append("standalone_divider:%s" % rel)
                    break

    report["ok"] = len(report["errors"]) == 0
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
