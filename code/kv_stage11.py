from __future__ import annotations

import argparse
import json

import numpy as np

import kv_posctrl as pc
import kv_splice_pilot as kp
import kv_stage9 as s9
from kv_stage8 import APPRAISAL, appraisal_histories, diff_span, splice

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sure", type=int, default=4)
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sp = kp.Splicer(args.model, args.sure, fp32_head=True)
    keys = APPRAISAL + ["N"]
    ro_all = s9.READOUTS
    with open(args.out, "w") as f:
        f.write(json.dumps({"meta": vars(args), "d_list": s9.D_LIST, "readouts": ro_all}) + "\n")
        for i in range(args.n):
            hs = appraisal_histories(np.random.default_rng([args.seed, i, 8]))
            seg = {ro: {k: sp.segments(hs[k], args.L, ro) for k in keys} for ro in ro_all}
            ctx = {k: seg[ro_all[0]][k][0] + seg[ro_all[0]][k][1] + seg[ro_all[0]][k][2] for k in keys}
            for ro in ro_all:
                assert all(s[0] + s[1] + s[2] == ctx[k] for k, s in seg[ro].items())
            a, b = diff_span(list(ctx.values()))
            anchor = len(seg["c"]["N"][0]) + len(seg["c"]["N"][1])
            n = len(ctx["N"])
            kvs = {k: pc.kv_only(sp, ids) for k, ids in ctx.items()}
            caches = {"own": kvs}
            for d in s9.D_LIST:
                if anchor + d <= n:
                    caches[d] = {k: splice(kvs["N"], kvs[k], a, anchor + d) for k in APPRAISAL}
            rec = {"i": i, "a": a, "b": b, "anchor": anchor, "n_ctx": n, "y": {}, "lp": {}}
            for ro in ro_all:
                d_ids, opts = seg[ro]["N"][3], seg[ro]["N"][4]
                first = [sp.enc(o)[0] for o in opts]
                rec["y"][ro], rec["lp"][ro] = {}, {}
                for c, cs in caches.items():
                    rec["y"][ro][str(c)], rec["lp"][ro][str(c)] = {}, {}
                    for k, kv in cs.items():
                        p, logp = sp.read(kv, d_ids, opts)
                        rec["y"][ro][str(c)][k] = s9.score(ro, p)
                        rec["lp"][ro][str(c)][k] = [round(float(x), 5) for x in logp[first].cpu()]
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"item {i} done", flush=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()
