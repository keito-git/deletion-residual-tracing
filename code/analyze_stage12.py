from __future__ import annotations

import argparse
import json

import numpy as np

from analyze_stage11 import W, scale_b

B = 10_000
CELLS_R = ["drop:B", "drop:C", "block:B", "block:C", "dropK:B", "dropV:B"]

def pct(x: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    targets = args.targets.split(",")
    out = {}
    for fn in args.files:
        lines = open(fn).read().splitlines()
        head = json.loads(lines[0])
        R = [json.loads(x) for x in lines[1:]]
        idx = np.random.default_rng(20261125).integers(0, len(R), (B, len(R)))
        cells = list(R[0]["lp"]["quit"].keys())
        res = {"n": len(R), "meta": head["meta"], "readouts": {}}
        boot_u = {}
        for ro in head["readouts"]:
            con = {c: np.array([sum(W[h] * scale_b(ro, r["lp"][ro][c][h]) for h in W) for r in R]) for c in cells}
            bm = {c: con[c][idx].mean(1) for c in cells}
            te, c0 = con["own"].mean(), con["0"].mean()
            d = {"TE": round(float(te), 4), "TE_ci": pct(bm["own"]), "C0": round(float(c0), 4), "C0_ci": pct(bm["0"])}
            d["evaluable"] = bool(np.prod(d["TE_ci"]) > 0 and np.prod(d["C0_ci"]) > 0)
            u = np.sign(te) * (bm["0"] - bm["drop:B"]) / np.abs(bm["own"])
            boot_u[ro] = u
            d["u"] = round(float(np.sign(te) * (c0 - con["drop:B"].mean()) / abs(te)), 4)
            d["u_ci"] = pct(u)
            for c in CELLS_R:
                d[f"removed:{c}"] = round(float(1 - con[c].mean() / c0), 4)
                d[f"removed:{c}_ci"] = pct(1 - bm[c] / bm["0"])
            d["kept"] = round(float(con["keep:B"].mean() / c0), 4)
            d["kept_ci"] = pct(bm["keep:B"] / bm["0"])
            res["readouts"][ro] = d
        hyp = {}
        for t in targets:
            d = res["readouts"][t]
            if not d["evaluable"]:
                hyp[t] = {"evaluable": False}
                continue
            h = {"H12a": d["removed:drop:B_ci"][0] > 0.5 and d["removed:drop:C_ci"][1] < 0.5,
                 "H12b": d["kept_ci"][0] > 0.5,
                 "H12c": d["removed:block:B_ci"][0] > 0.5 and d["removed:block:C_ci"][1] < 0.5}
            diffs = {r: pct(boot_u[t] - boot_u[r]) for r in ("c", "c3")}
            h["H12d"] = all(v[0] > 0 for v in diffs.values())
            h["H12d_diff_ci"] = diffs
            hyp[t] = h
        res["hypotheses"] = hyp
        out[fn] = res
        print(fn, "n", len(R), "band", head["meta"]["band"], "ctrl", head["meta"]["ctrl"])
        for ro, d in res["readouts"].items():
            print(f"  {ro:4s} TE {d['TE']:+.3f} {d['TE_ci']} C0 {d['C0']:+.3f} {d['C0_ci']} eval {d['evaluable']} "
                  f"u {d['u']:+.3f} {d['u_ci']}")
            print("       " + "  ".join(f"rm[{c}] {d['removed:' + c]:+.2f}" for c in CELLS_R)
                  + f"  kept {d['kept']:+.2f}")
        print("  hypotheses", json.dumps(hyp))
    json.dump(out, open("stage12_summary.json", "w"), indent=1)

if __name__ == "__main__":
    main()
