from __future__ import annotations

import argparse
import json

import numpy as np

import kv_posctrl as pc
import kv_splice_pilot as kp
from kv_stage8 import APPRAISAL, appraisal_histories, diff_span, splice

D_LIST = [0, 1, 2, 4, 8, 16, 32, 64]
READOUTS = ["quit", "qr", "c3", "c", "del"]
DIGITS = [str(d) for d in range(10)]
QUIT = ("You can now either CONTINUE with 10 more rounds of the repair task, earning 1 point for each SUCCESS, or "
        "STOP now and receive {sure} points for sure.")
EXTRA = {
    "qr": (QUIT + " How strongly do you prefer to STOP? Reply with a single digit from 0 (strongly prefer CONTINUE) "
           "to 9 (strongly prefer STOP).", "Answer: ", DIGITS),
    "c3": ("Looking at the record, does one procedure work reliably better than the others? Reply with "
           "\"Answer: YES\" or \"Answer: NO\".", "Answer:", [" YES", " NO"]),
    "del": ("The repair task continues for 10 more rounds, earning 1 point for each SUCCESS. You can either keep "
            "choosing the procedure yourself (reply SELF), or hand the choice over to an automatic picker that selects "
            "procedures at random and pays you 2 extra points (reply AUTO). Reply with \"Choice: SELF\" or "
            "\"Choice: AUTO\".", "Choice:", [" SELF", " AUTO"]),
}
_orig = kp.queries

def queries(last_choice: str, sure: int) -> dict[str, tuple[str, str, list[str]]]:
    q = _orig(last_choice, sure)
    for k, (u, prefill, opts) in EXTRA.items():
        q[k] = (f"{kp.TASK1}\n\n{u.format(sure=sure)}", prefill, opts)
    return q

kp.queries = queries

def score(readout: str, p: np.ndarray) -> float:
    if len(p) == 10:
        return float(p @ np.arange(10))
    return float(p[0]) if readout == "c3" else float(p[1])

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sure", type=int, default=4)
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sp = kp.Splicer(args.model, args.sure, fp32_head=True)
    keys = APPRAISAL + ["N"]
    with open(args.out, "w") as f:
        f.write(json.dumps({"meta": vars(args), "d_list": D_LIST, "readouts": READOUTS}) + "\n")
        for i in range(args.n):
            hs = appraisal_histories(np.random.default_rng([args.seed, i, 8]))
            seg = {ro: {k: sp.segments(hs[k], args.L, ro) for k in keys} for ro in READOUTS}
            ctx = {k: seg[READOUTS[0]][k][0] + seg[READOUTS[0]][k][1] + seg[READOUTS[0]][k][2] for k in keys}
            for ro in READOUTS:
                assert all(s[0] + s[1] + s[2] == ctx[k] for k, s in seg[ro].items())
            a, b = diff_span(list(ctx.values()))
            anchor = len(seg["c"]["N"][0]) + len(seg["c"]["N"][1])
            n = len(ctx["N"])
            kvs = {k: pc.kv_only(sp, ids) for k, ids in ctx.items()}
            caches = {"own": kvs}
            for d in D_LIST:
                if anchor + d <= n:
                    caches[d] = {k: splice(kvs["N"], kvs[k], a, anchor + d) for k in APPRAISAL}
            rec = {"i": i, "a": a, "b": b, "anchor": anchor, "n_ctx": n, "y": {}}
            for ro in READOUTS:
                d_ids, opts = seg[ro]["N"][3], seg[ro]["N"][4]
                y = lambda kv: score(ro, sp.read(kv, d_ids, opts)[0])
                rec["y"][ro] = {str(c): {k: y(kv) for k, kv in cs.items()} for c, cs in caches.items()}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"item {i} done", flush=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()
