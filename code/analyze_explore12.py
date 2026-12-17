from __future__ import annotations

import json
import sys

import numpy as np

from analyze_stage11 import W, scale_b

B = 10_000

def main() -> None:
    for fn in sys.argv[1:]:
        lines = open(fn).read().splitlines()
        head = json.loads(lines[0])
        R = [json.loads(x) for x in lines[1:]]
        idx = np.random.default_rng(20261124).integers(0, len(R), (B, len(R)))
        cells = list(R[0]["lp"]["quit"].keys())
        bands = sorted({int(c.split(":")[1]) for c in cells if ":" in c})
        print(fn, "n", len(R), "layers", R[0]["n_layers"])
        for ro in head["readouts"]:
            con = {c: np.array([sum(W[h] * scale_b(ro, r["lp"][ro][c][h]) for h in W) for r in R]) for c in cells}
            te, c0 = con["own"].mean(), con["0"].mean()
            b0 = con["0"][idx].mean(1)
            s0 = np.percentile(np.sign(te) * b0 / np.abs(con["own"][idx].mean(1)), [2.5, 97.5])
            print(f"  {ro:4s} TE {te:+.3f} C0 {c0:+.3f} share0 {np.sign(te) * c0 / abs(te):+.3f} [{s0[0]:+.3f},{s0[1]:+.3f}]")
            for l0 in bands:
                rm = 1 - con[f"drop:{l0}"][idx].mean(1) / b0
                kp_ = con[f"keep:{l0}"][idx].mean(1) / b0
                print(f"     L{l0:02d} removed {1 - con[f'drop:{l0}'].mean() / c0:+.2f} "
                      f"[{np.percentile(rm, 2.5):+.2f},{np.percentile(rm, 97.5):+.2f}]  "
                      f"kept {con[f'keep:{l0}'].mean() / c0:+.2f} "
                      f"[{np.percentile(kp_, 2.5):+.2f},{np.percentile(kp_, 97.5):+.2f}]")

if __name__ == "__main__":
    main()
