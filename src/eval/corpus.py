#!/usr/bin/env python
"""Corpus manifest loader (B1 / #4181). Resolves per-member recipes from corpus/corpus.json to absolute
repo-relative paths. Each member is a .NET library + its xUnit test project pinned to one TFM."""
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent.parent   # repo root (src/eval/.. /..)
MANIFEST = REPO / "corpus" / "corpus.json"


def load():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def members():
    return load()["members"]


def member(name):
    for m in members():
        if m["name"] == name:
            return resolve(m)
    raise KeyError(f"corpus member not found: {name} (have {[m['name'] for m in members()]})")


def resolve(m):
    """Return a copy of the member with test_proj/test_bin resolved to absolute paths."""
    r = dict(m)
    r["test_proj_abs"] = str(REPO / m["test_proj"])
    r["test_bin_abs"] = str(REPO / m["test_bin"])
    return r
