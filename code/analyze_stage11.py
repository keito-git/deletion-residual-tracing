from __future__ import annotations

import argparse
import json

import numpy as np

B = 10_000
SESOI = 0.1
W = {"hc15": .5, "hc5": .5, "lc15": -.5, "lc5": -.5}
TARGET = {"quit": 1, "c3": 0, "del": 1}

def lg(x: np.ndarray, eps: float) -> np.ndarray:
    x = np.clip(x, eps, 1 - eps)
    return np.log(x / (1 - x))

def ci(x: np.ndarray) -> list[float]:
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

def klass(lo: float, hi: float) -> str:
    if lo > SESOI:
        return "carry"
    if hi < -SESOI:
        return "reverse"
    if -SESOI <= lo and hi <= SESOI:
        return "bound"
    return "unclear"

def scale_b(ro: str, lp: list[float]) -> float:
    lp = np.asarray(lp)
    if ro in TARGET:
        t = TARGET[ro]
        return float(lp[t] - lp[1 - t])
    p = np.exp(lp - lp.max())
    p /= p.sum()
    return float(lg(np.array([p @ np.arange(10) / 9]), 1e-12)[0])

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {}
    for fn in args.main:
        lines = open(fn).read().splitlines()
        head = json.loads(lines[0])
        R = [json.loads(x) for x in lines[1:]]
        model = head["meta"]["model"].split("models--")[-1].split("/")[0]
        idx = np.random.default_rng(20261123).integers(0, len(R), (B, len(R)))
        out = {"n": len(R), "readouts": {}}
        for ro in head["readouts"]:
            o = {}
            for sc in ("A", "B"):
                if sc == "A":
                    f = (lambda r, c, h: lg(np.array([r["y"][ro][c][h] / (9 if ro in ("qr", "c") else 1)]), 1e-4)[0])
                else:
                    f = (lambda r, c, h: scale_b(ro, r["lp"][ro][c][h]))
                te = np.array([sum(W[h] * f(r, "own", h) for h in W) for r in R])
                c0 = np.array([sum(W[h] * f(r, "0", h) for h in W) for r in R])
                sign = np.sign(te.mean()) or 1.0
                te_ci = ci(te[idx].mean(1))
                inc = bool(te_ci[0] > 0 or te_ci[1] < 0)
                s_ci = ci(sign * c0[idx].mean(1) / np.abs(te[idx].mean(1)))
                o[sc] = {"TE": float(te.mean()), "TE_ci": te_ci, "included": inc, "C0": float(c0.mean()),
                         "C0_ci": ci(c0[idx].mean(1)), "share0": float(sign * c0.mean() / abs(te.mean())),
                         "share0_ci": s_ci, "class": klass(*s_ci) if inc else "not valid"}
            o["robust"] = (o["A"]["included"] and o["B"]["included"] and o["A"]["class"] == o["B"]["class"])
            o["robust_class"] = o["B"]["class"] if o["robust"] else None
            out["readouts"][ro] = o
        rc = [v["robust_class"] for v in out["readouts"].values()]
        out["H11b_dissociation"] = "carry" in rc and "bound" in rc
        res[model] = out
    h11a = {}
    for m, ro in (("Qwen--Qwen3-4B", "quit"), ("Qwen--Qwen3-14B", "del")):
        if m in res:
            o = res[m]["readouts"][ro]
            h11a[f"{m}:{ro}"] = {"A": o["A"]["class"], "B": o["B"]["class"], "supported": o["robust_class"] == "reverse"}
    summary = {"models": res, "H11a": h11a,
               "H11b": {m: v["H11b_dissociation"] for m, v in res.items()},
               "H11b_count": f"{sum(v['H11b_dissociation'] for v in res.values())}/{len(res)}"}
    json.dump(summary, open(args.out, "w"), indent=1)
    for m, v in res.items():
        print(m, "n", v["n"], "dissociation", v["H11b_dissociation"])
        for ro, o in v["readouts"].items():
            print(f"  {ro:4s} " + " | ".join(
                f"{sc} TE {o[sc]['TE']:+.3f} s0 {o[sc]['share0']:+.3f} [{o[sc]['share0_ci'][0]:+.3f},"
                f"{o[sc]['share0_ci'][1]:+.3f}] {o[sc]['class']}" for sc in ("A", "B")) + f" | robust {o['robust_class']}")
    print("H11a", json.dumps(h11a))
    print("H11b", summary["H11b_count"])

if __name__ == "__main__":
    main()
