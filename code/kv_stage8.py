from __future__ import annotations

import argparse
import json

import numpy as np
import torch

import kv_posctrl as pc
import kv_splice_pilot as kp
from kv_stage3 import HIST, histories

D_LIST = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
APPRAISAL = ["hc15", "lc15", "hc5", "lc5"]

def appraisal_histories(rng: np.random.Generator) -> dict[str, list[tuple[str, bool]]]:
    x, y, z = rng.permutation(kp.LETTERS)
    head = kp.N_ROUNDS - 3
    last = [(x, True), (y, False), (x, True)]
    out = {}
    for rate in (15, 5, 10):
        w = np.zeros(head, bool)
        w[rng.choice(head, rate - 2, replace=False)] = True
        hc = [x if s else (y if rng.random() < .5 else z) for s in w]
        lc = list(rng.permutation(hc))
        if rate == 10:
            out["N"] = list(zip(lc, w.tolist())) + last
        else:
            out[f"hc{rate}"] = list(zip(hc, w.tolist())) + last
            out[f"lc{rate}"] = list(zip(lc, w.tolist())) + last
    return out

def splice(kv_ref, kv_h, a: int, c: int):
    return [(torch.cat([kh[:, :, :a], kr[:, :, a:c], kh[:, :, c:]], 2),
             torch.cat([vh[:, :, :a], vr[:, :, a:c], vh[:, :, c:]], 2)) for (kr, vr), (kh, vh) in zip(kv_ref, kv_h)]

def diff_span(seqs: list[list[int]]) -> tuple[int, int]:
    n = len(seqs[0])
    assert all(len(s) == n for s in seqs), "token lengths differ"
    idx = [i for i in range(n) if len({s[i] for s in seqs}) > 1]
    return idx[0], idx[-1] + 1

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=["history", "appraisal", "field"], required=True)
    ap.add_argument("--readouts", nargs="+", default=["v", "quit"])
    ap.add_argument("--sure", type=int, default=4)
    ap.add_argument("--field_pos", choices=["mid", "end"], default="mid")
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sp = kp.Splicer(args.model, args.sure, fp32_head=True)
    with open(args.out, "w") as f:
        f.write(json.dumps({"meta": vars(args), "d_list": D_LIST}) + "\n")
        for i in range(args.n):
            if args.task in ("history", "appraisal"):
                if args.task == "history":
                    hs, keys = histories(np.random.default_rng([args.seed, i])), HIST
                else:
                    hs, keys = appraisal_histories(np.random.default_rng([args.seed, i, 8])), APPRAISAL
                ref = "N"
                jobs = []
                for ro in args.readouts:
                    seg = {k: sp.segments(hs[k], args.L, ro) for k in keys + [ref]}
                    jobs.append((ro, seg, seg[ref][4], lambda p, ro=ro: kp.score(ro, p)))
            else:
                task = "field_grade_end" if args.field_pos == "end" else "field_grade"
                hd, intro, q, opts, _ = pc.item(task, np.random.default_rng([args.seed, i, 7]))
                keys, ref = ["A"], "B"
                seg = {k: pc.segments(sp, intro, h, q, args.L, "Answer: ") + (opts,) for k, h in hd.items()}
                jobs = [("grade", seg, opts, lambda p: float(p @ np.arange(10)) / 9)]
            for ro, seg, opts, sc in jobs:
                ctx = {k: s[0] + s[1] + s[2] for k, s in seg.items()}
                d_ids = seg[ref][3]
                assert all(s[3] == d_ids for s in seg.values())
                a, b = diff_span(list(ctx.values()))
                n = len(ctx[ref])
                kvs = {k: pc.kv_only(sp, ids) for k, ids in ctx.items()}
                y = lambda kv: sc(sp.read(kv, d_ids, opts)[0])
                anchor = b
                if args.task == "appraisal":
                    anchor = len(seg[ref][0]) + len(seg[ref][1])
                    assert anchor >= b
                rec = {"i": i, "readout": ro, "a": a, "b": b, "anchor": anchor, "n_ctx": n,
                       "own": {k: y(kvs[k]) for k in kvs}, "cut": {}, "cut_diff": {},
                       "span_text": sp.tok.decode(ctx[ref][a:b])[-40:], "after_text": sp.tok.decode(ctx[ref][anchor:anchor + 64])}
                for d in D_LIST:
                    c = anchor + d
                    if c > n:
                        break
                    rec["cut"][d] = {k: y(splice(kvs[ref], kvs[k], a, c)) for k in keys}
                if args.task == "appraisal":
                    for d in (0, 1, 2, 4, 8, 16):
                        if b + d <= anchor:
                            rec["cut_diff"][d] = {k: y(splice(kvs[ref], kvs[k], a, b + d)) for k in keys}
                f.write(json.dumps(rec) + "\n")
                f.flush()
            print(f"item {i} done", flush=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()
