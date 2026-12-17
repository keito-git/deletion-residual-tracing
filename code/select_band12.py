from __future__ import annotations

import json
import sys

import numpy as np

from analyze_stage11 import W, scale_b

lines = open(sys.argv[1]).read().splitlines()
R = [json.loads(x) for x in lines[1:]]
n_layers = R[0]["n_layers"]
cells = R[0]["lp"]["quit"].keys()
con = {c: np.mean([sum(W[h] * scale_b("quit", r["lp"]["quit"][c][h]) for h in W) for r in R]) for c in cells}
rm = {int(c.split(":")[1]): 1 - con[c] / con["0"] for c in cells if c.startswith("drop:")}
l0 = max(rm, key=rm.get)
print(f"{l0}-{min(l0 + 3, n_layers - 1)}")
