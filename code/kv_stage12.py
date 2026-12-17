from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import transformers.models.qwen3.modeling_qwen3 as mq

import kv_posctrl as pc
import kv_splice_pilot as kp
import kv_stage9 as s9
from kv_stage8 import APPRAISAL, appraisal_histories, diff_span

BLOCK: dict = {"layers": set(), "lo": 0, "hi": 0}
_eager = mq.eager_attention_forward

def _eager_block(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    if module.layer_idx in BLOCK["layers"]:
        assert attention_mask is not None
        attention_mask = attention_mask.clone()
        attention_mask[..., BLOCK["lo"]:BLOCK["hi"]] = torch.finfo(attention_mask.dtype).min
    return _eager(module, query, key, value, attention_mask, scaling, dropout, **kw)

mq.eager_attention_forward = _eager_block

def band(s: str) -> set[int]:
    lo, hi = map(int, s.split("-"))
    return set(range(lo, hi + 1))

def mix(kv_ref, kv_h, a: int, anchor: int, ref_k: set[int], ref_v: set[int]):
    out = []
    for li, ((kr, vr), (kh, vh)) in enumerate(zip(kv_ref, kv_h)):
        k_after = kr if li in ref_k else kh
        v_after = vr if li in ref_v else vh
        out.append((torch.cat([kh[:, :, :a], kr[:, :, a:anchor], k_after[:, :, anchor:]], 2),
                    torch.cat([vh[:, :, :a], vr[:, :, a:anchor], v_after[:, :, anchor:]], 2)))
    return out

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--band", required=True)
    ap.add_argument("--ctrl", required=True)
    ap.add_argument("--sure", type=int, default=4)
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--check", action="store_true", help="also verify that an empty block equals cell 0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sp = kp.Splicer(args.model, args.sure, fp32_head=True)
    bands = {"B": band(args.band), "C": band(args.ctrl)}
    ro_all = s9.READOUTS
    with open(args.out, "w") as f:
        f.write(json.dumps({"meta": vars(args), "readouts": ro_all}) + "\n")
        for i in range(args.n):
            hs = appraisal_histories(np.random.default_rng([args.seed, i, 8]))
            keys = APPRAISAL + ["N"]
            seg = {ro: {k: sp.segments(hs[k], args.L, ro) for k in keys} for ro in ro_all}
            ctx = {k: seg[ro_all[0]][k][0] + seg[ro_all[0]][k][1] + seg[ro_all[0]][k][2] for k in keys}
            for ro in ro_all:
                assert all(s[0] + s[1] + s[2] == ctx[k] for k, s in seg[ro].items())
            a, b = diff_span(list(ctx.values()))
            anchor = len(seg["c"]["N"][0]) + len(seg["c"]["N"][1])
            kvs = {k: pc.kv_only(sp, ids) for k, ids in ctx.items()}
            n_layers, n_ctx = len(kvs["N"]), kvs["N"][0][0].shape[2]
            all_l = set(range(n_layers))
            base = {k: mix(kvs["N"], kvs[k], a, anchor, set(), set()) for k in APPRAISAL}
            cells = {"own": (kvs, set()), "0": (base, set())}
            for x, ls in bands.items():
                cells[f"drop:{x}"] = ({k: mix(kvs["N"], kvs[k], a, anchor, ls, ls) for k in APPRAISAL}, set())
                cells[f"keep:{x}"] = ({k: mix(kvs["N"], kvs[k], a, anchor, all_l - ls, all_l - ls)
                                       for k in APPRAISAL}, set())
                cells[f"dropK:{x}"] = ({k: mix(kvs["N"], kvs[k], a, anchor, ls, set()) for k in APPRAISAL}, set())
                cells[f"dropV:{x}"] = ({k: mix(kvs["N"], kvs[k], a, anchor, set(), ls) for k in APPRAISAL}, set())
                cells[f"block:{x}"] = (base, ls)
            rec = {"i": i, "a": a, "anchor": anchor, "n_ctx": n_ctx, "n_layers": n_layers, "y": {}, "lp": {}}
            BLOCK["lo"], BLOCK["hi"] = anchor, n_ctx
            for ro in ro_all:
                d_ids, opts = seg[ro]["N"][3], seg[ro]["N"][4]
                first = [sp.enc(o)[0] for o in opts]
                rec["y"][ro], rec["lp"][ro] = {}, {}
                for c, (cs, blk) in cells.items():
                    rec["y"][ro][c], rec["lp"][ro][c] = {}, {}
                    for k, kv in cs.items():
                        BLOCK["layers"] = blk
                        p, logp = sp.read(kv, d_ids, opts)
                        BLOCK["layers"] = set()
                        rec["y"][ro][c][k] = s9.score(ro, p)
                        rec["lp"][ro][c][k] = [round(float(x), 5) for x in logp[first].cpu()]
                if args.check and i == 0:
                    k = APPRAISAL[0]
                    _, l0 = sp.read(base[k], d_ids, opts)
                    BLOCK["layers"] = set()
                    _, l1 = sp.read(base[k], d_ids, opts)
                    BLOCK["layers"] = all_l
                    _, l2 = sp.read(base[k], d_ids, opts)
                    BLOCK["layers"] = set()
                    print("check", ro, "empty-block diff", float((l0 - l1).abs().max()),
                          "all-block diff", float((l0[first] - l2[first]).abs().max()), flush=True)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"item {i} done", flush=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()
