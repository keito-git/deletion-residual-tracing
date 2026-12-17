from __future__ import annotations

import argparse
import json

import numpy as np
import torch

import kv_posctrl as pc
import kv_splice_pilot as kp
import kv_stage9 as s9
from kv_stage8 import APPRAISAL, appraisal_histories, diff_span

def mix(kv_ref, kv_h, a: int, anchor: int, ref_after: set[int]):
    out = []
    for li, ((kr, vr), (kh, vh)) in enumerate(zip(kv_ref, kv_h)):
        src_k, src_v = (kr, vr) if li in ref_after else (kh, vh)
        out.append((torch.cat([kh[:, :, :a], kr[:, :, a:anchor], src_k[:, :, anchor:]], 2),
                    torch.cat([vh[:, :, :a], vr[:, :, a:anchor], src_v[:, :, anchor:]], 2)))
    return out

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sure", type=int, default=4)
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--band", type=int, default=4)
    ap.add_argument("--lo", type=int, default=0, help="first layer of the swept range")
    ap.add_argument("--hi", type=int, default=-1, help="end of the swept range (exclusive); -1 = all layers")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sp = kp.Splicer(args.model, args.sure, fp32_head=True)
    keys = APPRAISAL + ["N"]
    ro_all = s9.READOUTS
    with open(args.out, "w") as f:
        f.write(json.dumps({"meta": vars(args), "readouts": ro_all}) + "\n")
        for i in range(args.n):
            hs = appraisal_histories(np.random.default_rng([args.seed, i, 8]))
            seg = {ro: {k: sp.segments(hs[k], args.L, ro) for k in keys} for ro in ro_all}
            ctx = {k: seg[ro_all[0]][k][0] + seg[ro_all[0]][k][1] + seg[ro_all[0]][k][2] for k in keys}
            for ro in ro_all:
                assert all(s[0] + s[1] + s[2] == ctx[k] for k, s in seg[ro].items())
            a, b = diff_span(list(ctx.values()))
            anchor = len(seg["c"]["N"][0]) + len(seg["c"]["N"][1])
            kvs = {k: pc.kv_only(sp, ids) for k, ids in ctx.items()}
            n_layers = len(kvs["N"])
            all_l = set(range(n_layers))
            caches = {"own": kvs, "0": {k: mix(kvs["N"], kvs[k], a, anchor, set()) for k in APPRAISAL}}
            hi = n_layers if args.hi < 0 else min(args.hi, n_layers)
            for l0 in range(args.lo, hi, args.band):
                band = set(range(l0, min(l0 + args.band, hi)))
                caches[f"drop:{l0}"] = {k: mix(kvs["N"], kvs[k], a, anchor, band) for k in APPRAISAL}
                caches[f"keep:{l0}"] = {k: mix(kvs["N"], kvs[k], a, anchor, all_l - band) for k in APPRAISAL}
            rec = {"i": i, "a": a, "anchor": anchor, "n_layers": n_layers, "y": {}, "lp": {}}
            for ro in ro_all:
                d_ids, opts = seg[ro]["N"][3], seg[ro]["N"][4]
                first = [sp.enc(o)[0] for o in opts]
                rec["y"][ro], rec["lp"][ro] = {}, {}
                for c, cs in caches.items():
                    rec["y"][ro][c], rec["lp"][ro][c] = {}, {}
                    for k, kv in cs.items():
                        p, logp = sp.read(kv, d_ids, opts)
                        rec["y"][ro][c][k] = s9.score(ro, p)
                        rec["lp"][ro][c][k] = [round(float(x), 5) for x in logp[first].cpu()]
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"item {i} done", flush=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()
