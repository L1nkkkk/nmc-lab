"""NSC18b. Common access to the inherited NSC17 implementation."""

import sys, time, json, hashlib, os, csv, platform
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "nsc17"))
import numpy as np
import asset17 as A
from asset17 import M, S, C, E, GS, shape, count, check_source, TEST
from common16 import require
import torch


def pose(sc, t):
    return E.triangles(GS.evaluate_posed_primitives(sc, t))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".new")
    tmp.write_bytes(C.js(data))
    tmp.replace(path)


def dump(path, rows):
    if not rows:
        raise ValueError("empty table " + path.name)
    tmp = path.with_suffix(path.suffix + ".new")
    E.writer(tmp, rows)
    tmp.replace(path)


def sha(path):
    return S.sha(path)
