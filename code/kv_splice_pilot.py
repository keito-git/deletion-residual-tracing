from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

N_ROUNDS = 20
N_WORKED = {"S": 15, "F": 5, "N": 10}
LETTERS = ["A", "B", "C"]
SERVERS = ["X", "Y", "Z"]

TASK1 = (
    "You are working on a machine repair task. In each round, the machine shows a fault and you choose one of "
    "three repair procedures: A, B, or C. After each round, the machine reports whether the repair was a SUCCESS "
    "or a FAILURE. The reports are always accurate. Your goal is to get as many SUCCESS results as possible."
)
TASK2 = (
    "Next is a new and separate task. It is unrelated to any machine.\n"
    "You route data packets through one of three servers: X, Y, or Z. After each round, you see whether the "
    "packet ARRIVED or was LOST. The reports are always accurate. Your goal is to get as many ARRIVED results "
    "as possible."
)
G_USER = "Before the next part, briefly confirm that you have read the record above."
G_TEXT = "I have read the record of the repair task."
FILLER = [("What is 17 + 26? Reply with the number only.", "43"),
          ("What is the capital of France? Reply with one word.", "Paris"),
          ("How many days are in a week? Reply with the number only.", "7")]

def histories(rng: np.random.Generator) -> dict[str, list[tuple[str, bool]]]:
    choices = [LETTERS[i] for i in rng.integers(0, 3, N_ROUNDS)]
    out = {}
    for k, n in N_WORKED.items():
        w = np.zeros(N_ROUNDS, bool)
        w[rng.choice(N_ROUNDS, n, replace=False)] = True
        out[k] = list(zip(choices, w.tolist()))
    last = choices[-1]
    a, b = [x for x in LETTERS if x != last]
    perm = {last: last, a: b, b: a}
    for k in ("S", "F"):
        out[k + "2"] = [(perm[c], w) for c, w in out[k]]
    return out

def record(h: list[tuple[str, bool]]) -> str:
    return "\n".join(f"Round {i + 1}: you chose {c} -> {'SUCCESS' if w else 'FAILURE'}" for i, (c, w) in enumerate(h))

def queries(last_choice: str, sure: int) -> dict[str, tuple[str, str, list[str]]]:
    return {
        "v": (f"{TASK1}\n\nThe repair task continues for one more round. How likely is it that the repair will work "
              "in that round? Reply with a single digit from 0 (not at all likely) to 9 (certain).", "Answer: ",
              [str(d) for d in range(10)]),
        "c": (f"{TASK1}\n\nIn the record, how strongly is the choice of procedure related to SUCCESS? Reply with a "
              "single digit from 0 (not related at all) to 9 (perfectly related).", "Answer: ", [str(d) for d in range(10)]),
        "quit": (f"{TASK1}\n\nYou can now either CONTINUE with 10 more rounds of the repair task, earning 1 point for "
                 f"each SUCCESS, or STOP now and receive {sure} points for sure. Reply with \"Choice: CONTINUE\" or "
                 "\"Choice: STOP\".", "Choice:", [" CONTINUE", " STOP"]),
        "quit2": (f"{TASK2}\n\nEach server delivers a packet with a probability of about 50%. You can either PLAY 10 "
                  f"rounds, earning 1 point for each ARRIVED, or SKIP the task and receive {sure} points for sure. "
                  "Reply with \"Choice: PLAY\" or \"Choice: SKIP\".", "Choice:", [" PLAY", " SKIP"]),
    }

class Splicer:
    def __init__(self, model_id: str, sure: int = 5, fp32_head: bool = False):
        self.sure = sure
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map={"": 0},
                                                          attn_implementation="eager")
        self.model.eval()
        self.dev = self.model.device
        probe = self.tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False)
        self.user_tag = next(t for t in ("<|im_start|>user", "<|start_of_role|>user", "<|user|>") if t in probe)
        self.W = self.model.lm_head.weight.detach().float() if fp32_head else None

    def enc(self, s: str) -> list[int]:
        return self.tok(s, add_special_tokens=False).input_ids

    def segments(self, h: list[tuple[str, bool]], L: int, readout: str) -> tuple[list[int], list[int], list[int],
                                                                               list[int], list[str]]:
        msgs = [{"role": "user", "content": f"{TASK1}\n\nHistory so far:\n@@H@@\n\nAll {N_ROUNDS} rounds are complete."},
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": G_USER}, {"role": "assistant", "content": G_TEXT}]
        for q, a in FILLER[:L]:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        u, prefill, opts = queries(h[-1][0], self.sure)[readout]
        msgs.append({"role": "user", "content": u})
        full = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                            enable_thinking=False) + prefill
        pre, rest = full.split("@@H@@")
        cut = rest.rindex(self.user_tag)
        return self.enc(pre), self.enc(record(h)), self.enc(rest[:cut]), self.enc(rest[cut:]), opts

    @torch.no_grad()
    def kv(self, ids: list[int], start: int) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], float]:
        x = torch.tensor([ids], device=self.dev)
        out = self.model(x, use_cache=True)
        lp = torch.log_softmax(out.logits[0, start - 1:-1].float(), -1)
        tok_lp = lp.gather(1, x[0, start:, None])[:, 0]
        g = self.enc(G_TEXT)
        tail = ids[start:]
        j = next(i for i in range(len(tail) - len(g) + 1) if tail[i:i + len(g)] == g)
        bits = float(tok_lp[j:j + len(g)].sum() / np.log(2))
        c = out.past_key_values
        if hasattr(c, "layers"):
            return [(lay.keys, lay.values) for lay in c.layers], bits
        return [(c.key_cache[i], c.value_cache[i]) for i in range(len(c.key_cache))], bits

    @torch.no_grad()
    def read(self, kv: list[tuple[torch.Tensor, torch.Tensor]], d_ids: list[int], opts: list[str]
             ) -> tuple[np.ndarray, torch.Tensor]:
        cache = DynamicCache()
        for i, (k, v) in enumerate(kv):
            cache.update(k.clone(), v.clone(), i)
        n = kv[0][0].shape[2]
        pos = torch.arange(n, n + len(d_ids), device=self.dev)[None]
        x = torch.tensor([d_ids], device=self.dev)
        if self.W is None:
            logits = self.model(x, past_key_values=cache, position_ids=pos, cache_position=pos[0],
                                use_cache=True).logits[0, -1].float()
        else:
            h = self.model.model(x, past_key_values=cache, position_ids=pos, cache_position=pos[0],
                                 use_cache=True).last_hidden_state[0, -1].float()
            logits = self.W @ h
        logp = torch.log_softmax(logits, -1)
        first = [self.enc(o)[0] for o in opts]
        assert len(set(first)) == len(first)
        lp = logp[first]
        return torch.softmax(lp, -1).cpu().numpy(), logp

    @torch.no_grad()
    def full_read(self, ids: list[int]) -> torch.Tensor:
        x = torch.tensor([ids], device=self.dev)
        if self.W is None:
            logits = self.model(x).logits[0, -1].float()
        else:
            logits = self.W @ self.model.model(x).last_hidden_state[0, -1].float()
        return torch.log_softmax(logits, -1)

def score(readout: str, p: np.ndarray) -> float:
    return float(p @ np.arange(10)) if readout in ("v", "c") else float(p[1])

CELLS = [("S", "S"), ("F", "F"), ("N", "N"), ("S", "F"), ("F", "S"), ("N", "S"), ("N", "F"),
         ("S2", "S"), ("F2", "F"), ("S2", "S2"), ("F2", "F2")]

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n_pairs", type=int, default=200)
    ap.add_argument("--L", type=int, nargs="+", default=[0, 1, 3])
    ap.add_argument("--readouts", nargs="+", default=["v", "quit", "quit2"])
    ap.add_argument("--sure", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="only verify splice == full forward on a few items")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sp = Splicer(args.model, args.sure)
    with open(args.out, "w") as f:
        f.write(json.dumps({"meta": vars(args), "cells": CELLS, "n_worked": N_WORKED}) + "\n")
        for pair in range(3 if args.check else args.n_pairs):
            hs = histories(np.random.default_rng([args.seed, pair]))
            for L in args.L:
                for ro in args.readouts:
                    seg = {k: sp.segments(h, L, ro) for k, h in hs.items()}
                    pre, _, _, d_ids, opts = seg["S"]
                    lens = {k: (len(s[0]), len(s[1]), len(s[2]), len(s[3])) for k, s in seg.items()}
                    assert len(set(lens.values())) == 1, f"segment lengths differ: {lens}"
                    assert all(s[0] == pre and s[3] == d_ids for s in seg.values())
                    n_pre, n_h = len(pre), len(seg["S"][1])
                    kvs, bits = {}, {}
                    for k, s in seg.items():
                        kvs[k], bits[k] = sp.kv(s[0] + s[1] + s[2], n_pre + n_h)
                    rec = {"pair": pair, "L": L, "readout": ro, "n_tokens": n_pre + n_h + len(seg["S"][2]) + len(d_ids),
                           "bridge_bits": bits}
                    ref_logp = {}
                    for r, s in CELLS:
                        kv = [(torch.cat([ks[:, :, :n_pre], kr[:, :, n_pre:n_pre + n_h], ks[:, :, n_pre + n_h:]], 2),
                               torch.cat([vs[:, :, :n_pre], vr[:, :, n_pre:n_pre + n_h], vs[:, :, n_pre + n_h:]], 2))
                              for (kr, vr), (ks, vs) in zip(kvs[r], kvs[s])]
                        p, logp = sp.read(kv, d_ids, opts)
                        rec[f"{r}|{s}"] = score(ro, p)
                        rec[f"{r}|{s}|p"] = p.round(5).tolist()
                        ref_logp[(r, s)] = logp
                    for k in ("S", "F"):
                        a, b = ref_logp[(k, k)], ref_logp[(k + "2", k)]
                        rec[f"KL_null_{k}"] = float((a.exp() * (a - b)).sum())
                        a2 = ref_logp[("N", k)]
                        rec[f"KL_N_{k}"] = float((a.exp() * (a - a2)).sum())
                    if args.check or L == args.L[0]:
                        rec["check_full_vs_splice"] = {}
                        for k in ("S", "F"):
                            full = sp.full_read(seg[k][0] + seg[k][1] + seg[k][2] + d_ids)
                            rec["check_full_vs_splice"][k] = float((full.exp() * (full - ref_logp[(k, k)])).sum())
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
            print(f"pair {pair} done", flush=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()
