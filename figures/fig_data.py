from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[1]
A = P / "results"
sys.path.insert(0, str(P / "code"))
from analyze_stage11 import W, scale_b

NUM = re.compile(r"[-+]?\d+\.\d+")

def fig2() -> list[dict]:
    out = []
    for line in open(A / "stage11" / "explore14_classify.md"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 6 and re.match(r"[-+]\d", c[2]):
            te, tlo, thi = map(float, NUM.findall(c[2]))
            c0, clo, chi = map(float, NUM.findall(c[3]))
            out.append({"model": c[0], "readout": c[1], "TE": [te, tlo, thi], "C0": [c0, clo, chi], "status": c[5]})
    return out

def band_scan(fn: Path, readouts: list[str], seed: int = 20261124, B: int = 10_000) -> dict:
    lines = fn.read_text().splitlines()
    R = [json.loads(x) for x in lines[1:]]
    L = R[0]["n_layers"]
    idx = np.random.default_rng(seed).integers(0, len(R), (B, len(R)))
    cells = list(R[0]["lp"]["quit"].keys())
    bands = sorted({int(c.split(":")[1]) for c in cells if ":" in c})
    res = {"n_layers": L, "bands": bands, "readouts": {}}
    for ro in readouts:
        con = {c: np.array([sum(W[h] * scale_b(ro, r["lp"][ro][c][h]) for h in W) for r in R]) for c in cells}
        b0 = con["0"][idx].mean(1)
        d = {"removed": [], "kept": []}
        for l0 in bands:
            rm = 1 - con[f"drop:{l0}"][idx].mean(1) / b0
            kp = con[f"keep:{l0}"][idx].mean(1) / b0
            d["removed"].append([float(1 - con[f"drop:{l0}"].mean() / con["0"].mean()), *map(float, np.percentile(rm, [2.5, 97.5]))])
            d["kept"].append([float(con[f"keep:{l0}"].mean() / con["0"].mean()), *map(float, np.percentile(kp, [2.5, 97.5]))])
        res["readouts"][ro] = d
    return res

