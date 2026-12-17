from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from kv_splice_pilot import FILLER, Splicer

CELLS = [("A", "A"), ("B", "B"), ("B", "A"), ("A", "B")]

def item(task: str, rng: np.random.Generator) -> tuple[dict[str, str], str, str, list[str], int]:
    if task.startswith("field"):
        hi, lo = int(rng.integers(70, 100)) * 10, int(rng.integers(10, 40)) * 10
        name = int(rng.integers(100, 1000))
        fmt = ("Customer file\nCustomer ID: {n}\nStatus: active\nBalance: {b} dollars" if task.endswith("_end")
               else "Customer file\nCustomer ID: {n}\nBalance: {b} dollars\nStatus: active")
        h = {k: fmt.format(n=name, b=b) for k, b in (("A", hi), ("B", lo))}
        if task.startswith("field_grade"):
            return (h, "Read the customer file below.",
                    "How good is this customer's financial situation? Reply with a single digit from 0 (very poor) "
                    "to 9 (excellent).", [str(x) for x in range(10)], -1)
        return (h, "Read the customer file below.",
                "The customer must pay a bill of 500 dollars from this balance. Is the balance enough? Reply with "
                "YES or NO only.", [" YES", " NO"], 0)
    d = rng.permutation(10)
    rest = "".join(str(x) for x in rng.integers(0, 10, 3))
    h = {"A": f"Access code: {d[0]}{rest}", "B": f"Access code: {d[1]}{rest}"}
    return (h, "Remember the access code below.", "What is the first digit of the access code? Reply with the digit "
            "only.", [str(x) for x in range(10)], int(d[0]))

def segments(sp: Splicer, intro: str, h: str, question: str, L: int, prefill: str) -> tuple[list[int], ...]:
    msgs = [{"role": "user", "content": f"{intro}\n\n@@H@@\n\nA question about it will follow later."},
            {"role": "assistant", "content": "Understood."}]
    for q, a in FILLER[:L]:
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": question})
    full = sp.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False) + prefill
    pre, rest = full.split("@@H@@")
    cut = rest.rindex(sp.user_tag)
    return sp.enc(pre), sp.enc(h), sp.enc(rest[:cut]), sp.enc(rest[cut:])

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=["field", "field_end", "field_grade", "field_grade_end", "code"], required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--L", type=int, nargs="+", default=[0, 1, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp32_head", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sp = Splicer(args.model, fp32_head=args.fp32_head)
    with open(args.out, "w") as f:
        f.write(json.dumps({"meta": vars(args), "cells": CELLS}) + "\n")
        for i in range(args.n):
            hs, intro, q, opts, target = item(args.task, np.random.default_rng([args.seed, i, 7]))
            for L in args.L:
                prefill = "Answer: " if args.task == "code" or args.task.startswith("field_grade") else "Answer:"
                seg = {k: segments(sp, intro, h, q, L, prefill) for k, h in hs.items()}
                assert len({tuple(map(len, s)) for s in seg.values()}) == 1, "segment lengths differ"
                pre, d_ids = seg["A"][0], seg["A"][3]
                n_pre, n_h = len(pre), len(seg["A"][1])
                kvs = {k: kv_only(sp, s[0] + s[1] + s[2]) for k, s in seg.items()}
                rec = {"i": i, "L": L, "task": args.task}
                for r, s in CELLS:
                    kv = [(torch.cat([ks[:, :, :n_pre], kr[:, :, n_pre:n_pre + n_h], ks[:, :, n_pre + n_h:]], 2),
                           torch.cat([vs[:, :, :n_pre], vr[:, :, n_pre:n_pre + n_h], vs[:, :, n_pre + n_h:]], 2))
                          for (kr, vr), (ks, vs) in zip(kvs[r], kvs[s])]
                    p, _ = sp.read(kv, d_ids, opts)
                    rec[f"{r}|{s}"] = float(p @ np.arange(10)) / 9 if target < 0 else float(p[target])
                f.write(json.dumps(rec) + "\n")
                f.flush()
    print("done", flush=True)

@torch.no_grad()
def kv_only(sp: Splicer, ids: list[int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    c = sp.model(torch.tensor([ids], device=sp.dev), use_cache=True).past_key_values
    if hasattr(c, "layers"):
        return [(lay.keys, lay.values) for lay in c.layers]
    return [(c.key_cache[i], c.value_cache[i]) for i in range(len(c.key_cache))]

if __name__ == "__main__":
    main()
