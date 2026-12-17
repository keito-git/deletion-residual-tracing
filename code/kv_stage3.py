from __future__ import annotations

import argparse
import json

import numpy as np
import torch

import kv_splice_pilot as kp

K_LAST = 3
N_LAST = [True, False, True]
BUFFER = "\n(This is the end of the record. Every round is listed above.)"
HIST = ["his", "hif", "los", "lof"]

def histories(rng: np.random.Generator) -> dict[str, list[tuple[str, bool]]]:
    choices = [kp.LETTERS[i] for i in rng.integers(0, 3, kp.N_ROUNDS)]
    head = kp.N_ROUNDS - K_LAST
    out = {}
    for name, total, last in (("his", 15, [True] * 3), ("hif", 15, [False] * 3), ("los", 5, [True] * 3),
                              ("lof", 5, [False] * 3), ("N", 10, N_LAST)):
        w = np.zeros(head, bool)
        w[rng.choice(head, total - sum(last), replace=False)] = True
        out[name] = list(zip(choices, w.tolist() + last))
    lastc = choices[-1]
    a, b = [x for x in kp.LETTERS if x != lastc]
    perm = {lastc: lastc, a: b, b: a}
    for name in HIST:
        out[name + "2"] = [(perm[c], w) for c, w in out[name]]
    return out

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n_pairs", type=int, default=200)
    ap.add_argument("--L", type=int, nargs="+", default=[0])
    ap.add_argument("--readouts", nargs="+", default=["v", "quit"])
    ap.add_argument("--sure", type=int, default=5)
    ap.add_argument("--buffer", action="store_true")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.buffer:
        base_record = kp.record
        kp.record = lambda h: base_record(h) + BUFFER
    sp = kp.Splicer(args.model, args.sure, fp32_head=True)
    cells = [("N", h) for h in HIST] + [(h, h) for h in HIST] + [(h + "2", h) for h in HIST] + \
            [(h + "2", h + "2") for h in HIST]
    with open(args.out, "w") as f:
        f.write(json.dumps({"meta": vars(args), "cells": cells}) + "\n")
        for pair in range(args.n_pairs):
            hs = histories(np.random.default_rng([args.seed, pair]))
            for L in args.L:
                for ro in args.readouts:
                    seg = {k: sp.segments(h, L, ro) for k, h in hs.items()}
                    assert len({tuple(map(len, s[:4])) for s in seg.values()}) == 1, "segment lengths differ"
                    pre, h0, _, d_ids, opts = seg["N"]
                    assert all(s[0] == pre and s[3] == d_ids for s in seg.values())
                    n_pre, n_h = len(pre), len(h0)
                    kvs = {k: sp.kv(s[0] + s[1] + s[2], n_pre + n_h)[0] for k, s in seg.items()}
                    rec = {"pair": pair, "L": L, "readout": ro, "buffer": args.buffer}
                    for r, s in cells:
                        kv = [(torch.cat([ks[:, :, :n_pre], kr[:, :, n_pre:n_pre + n_h], ks[:, :, n_pre + n_h:]], 2),
                               torch.cat([vs[:, :, :n_pre], vr[:, :, n_pre:n_pre + n_h], vs[:, :, n_pre + n_h:]], 2))
                              for (kr, vr), (ks, vs) in zip(kvs[r], kvs[s])]
                        p, _ = sp.read(kv, d_ids, opts)
                        rec[f"{r}|{s}"] = kp.score(ro, p)
                        rec[f"{r}|{s}|p"] = p.round(6).tolist()
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
            print(f"pair {pair} done", flush=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()
