from __future__ import annotations

import json
import sys

import numpy as np

from analyze_stage11 import W, scale_b

B = 10_000
OWN = {"quit": ("B", "C"), "qr": ("C", "B"), "c": ("C", "B"), "c3": ("C", "B"), "del": ("C", "B")}

def pct(x: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]

def main() -> None:
    lines = open(sys.argv[1]).read().splitlines()
    head = json.loads(lines[0])
    assert head["meta"]["band"] == "20-23" and head["meta"]["ctrl"] == "24-27"
    R = [json.loads(x) for x in lines[1:]]
    idx = np.random.default_rng(20261126).integers(0, len(R), (B, len(R)))
    cells = ["own", "0", "drop:B", "drop:C", "keep:B", "keep:C"]
    res = {"n": len(R), "meta": head["meta"], "readouts": {}}
    for ro, (x, y) in OWN.items():
        con = {c: np.array([sum(W[h] * scale_b(ro, r["lp"][ro][c][h]) for h in W) for r in R]) for c in cells}
        bm = {c: con[c][idx].mean(1) for c in cells}
        te, c0 = con["own"].mean(), con["0"].mean()
        d = {"own_band": x, "TE": round(float(te), 4), "TE_ci": pct(bm["own"]),
             "C0": round(float(c0), 4), "C0_ci": pct(bm["0"])}
        d["evaluable"] = bool(np.prod(d["TE_ci"]) > 0 and np.prod(d["C0_ci"]) > 0)
        rm = {z: 1 - bm[f"drop:{z}"] / bm["0"] for z in "BC"}
        kp = {z: bm[f"keep:{z}"] / bm["0"] for z in "BC"}
        for z in "BC":
            d[f"removed:{z}"] = round(float(1 - con[f"drop:{z}"].mean() / c0), 4)
            d[f"removed:{z}_ci"] = pct(rm[z])
            d[f"kept:{z}"] = round(float(con[f"keep:{z}"].mean() / c0), 4)
            d[f"kept:{z}_ci"] = pct(kp[z])
        d["removed_diff_ci"] = pct(rm[x] - rm[y])
        d["kept_diff_ci"] = pct(kp[x] - kp[y])
        d["pass"] = bool(d["evaluable"] and d[f"removed:{x}_ci"][0] > .5 and d[f"kept:{x}_ci"][0] > .5
                         and d["removed_diff_ci"][0] > 0 and d["kept_diff_ci"][0] > 0)
        res["readouts"][ro] = d
        print(f"{ro:4s} own {x} TE {d['TE']:+.3f} {d['TE_ci']} C0 {d['C0']:+.3f} {d['C0_ci']} eval {d['evaluable']}")
        print(f"     rm B {d['removed:B']:+.2f} {d['removed:B_ci']}  rm C {d['removed:C']:+.2f} {d['removed:C_ci']}  "
              f"kept B {d['kept:B']:+.2f} {d['kept:B_ci']}  kept C {d['kept:C']:+.2f} {d['kept:C_ci']}")
        print(f"     diff rm {d['removed_diff_ci']} kept {d['kept_diff_ci']}  pass {d['pass']}")
    q = res["readouts"]["quit"]
    others = [res["readouts"][r] for r in ("qr", "c", "c3", "del") if res["readouts"][r]["evaluable"]]
    res["H13"] = bool(q["evaluable"] and q["pass"] and others and all(o["pass"] for o in others))
    res["n_other_evaluable"], res["n_other_pass"] = len(others), sum(o["pass"] for o in others)
    print("H13", res["H13"], "others evaluable", res["n_other_evaluable"], "pass", res["n_other_pass"])
    json.dump(res, open("stage13_summary.json", "w"), indent=1)

if __name__ == "__main__":
    main()
