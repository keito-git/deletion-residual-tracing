from __future__ import annotations

import argparse
import json

import numpy as np

B = 10_000
SESOI = 0.1
W = {"cont": {"hc15": .5, "hc5": .5, "lc15": -.5, "lc5": -.5}, "rate": {"hc15": .5, "lc15": .5, "hc5": -.5, "lc5": -.5}}
RATING = ("qr", "c")

def lg(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 1e-4, 1 - 1e-4)
    return np.log(x / (1 - x))

def q(x: np.ndarray) -> list[float]:
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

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
        ds = [d for d in head["d_list"] if all(str(d) in r["y"]["c"] for r in R)]
        idx = np.random.default_rng(20261121).integers(0, len(R), (B, len(R)))
        out, boot0 = {"n": len(R), "d": ds, "readouts": {}}, {}
        for ro in head["readouts"]:
            t = (lambda x: lg(np.asarray(x) / 9)) if ro in RATING else (lambda x: lg(np.asarray(x)))
            o = {}
            for name, w in W.items():
                te = sum(w[h] * t([r["y"][ro]["own"][h] for r in R]) for h in w)
                cs = np.stack([sum(w[h] * t([r["y"][ro][str(d)][h] for r in R]) for h in w) for d in ds], 1)
                sign = np.sign(te.mean()) or 1.0
                bs = sign * cs[idx].mean(1) / np.abs(te[idx].mean(1))[:, None]
                te_ci = q(te[idx].mean(1))
                o[name] = {"TE": float(te.mean()), "TE_ci": te_ci, "included": bool(te_ci[0] > 0 or te_ci[1] < 0),
                           "share": (sign * cs.mean(0) / abs(te.mean())).tolist(),
                           "share_ci": np.percentile(bs, [2.5, 97.5], 0).T.tolist()}
                if name == "cont":
                    boot0[ro] = (float(sign * cs[:, 0].mean() / abs(te.mean())), bs[:, 0])
            out["readouts"][ro] = o
        inc = {ro: v["cont"]["included"] for ro, v in out["readouts"].items()}
        s0 = {ro: v["cont"]["share_ci"][0] for ro, v in out["readouts"].items()}
        hyp = {}
        if inc["c"] and inc["quit"]:
            hyp["H9a"] = bool(-SESOI <= s0["c"][0] and s0["c"][1] <= SESOI and s0["quit"][0] > SESOI)
        else:
            hyp["H9a"] = "not valid (inclusion)"
        hyp["H9b"] = bool(s0["del"][0] > SESOI) if inc["del"] else "not valid (inclusion)"
        if all(inc[r] for r in ("quit", "qr", "c3", "c")):
            p = {r: boot0[r][0] for r in boot0}
            b = {r: boot0[r][1] for r in boot0}
            eff = {"content": (lambda x: (x["quit"] + x["qr"]) / 2 - (x["c3"] + x["c"]) / 2),
                   "format": (lambda x: (x["quit"] + x["c3"]) / 2 - (x["qr"] + x["c"]) / 2),
                   "interaction": (lambda x: (x["quit"] - x["qr"]) - (x["c3"] - x["c"]))}
            hyp["H9c"] = {}
            for k, f in eff.items():
                ci = q(f(b))
                hyp["H9c"][k] = {"est": float(f(p)), "ci": ci, "supported": bool(ci[0] > 0 or ci[1] < 0)}
        else:
            hyp["H9c"] = "not valid (inclusion)"
        out["hypotheses"] = hyp
        res[model] = out
    json.dump(res, open(args.out, "w"), indent=1)
    for m, v in res.items():
        print(m, "n", v["n"])
        for ro, o in v["readouts"].items():
            for name, x in o.items():
                print(f"  {ro:4s} {name:4s} TE {x['TE']:.3f} {np.round(x['TE_ci'], 3)} incl {x['included']}  "
                      + " ".join(f"d{d}:{s:.3f}[{lo:.3f},{hi:.3f}]" for d, s, (lo, hi)
                                 in list(zip(v["d"], x["share"], x["share_ci"]))[:3])
                      + "  d16:" + f"{x['share'][v['d'].index(16)]:.3f}")
        print("  hypotheses", json.dumps(v["hypotheses"]))

if __name__ == "__main__":
    main()
