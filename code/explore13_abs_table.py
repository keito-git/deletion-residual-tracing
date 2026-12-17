import json
import sys

S = json.load(open(sys.argv[1]))["models"]
NAMES = {"Qwen--Qwen3-4B": "Qwen3-4B", "Qwen--Qwen3-8B": "Qwen3-8B", "Qwen--Qwen3-14B": "Qwen3-14B",
         "Qwen--Qwen2.5-7B-Instruct": "Qwen2.5-7B", "allenai--OLMo-2-1124-7B-Instruct": "OLMo-2-7B",
         "NousResearch--Hermes-3-Llama-3.1-8B": "Hermes-3-8B", "ibm-granite--granite-3.1-8b-instruct": "granite-3.1-8B"}

def excl(c):
    return c[0] > 0 or c[1] < 0

def status(o):
    if not excl(o["TE_ci"]):
        return "not identifiable"
    if not excl(o["C0_ci"]):
        return "not detected"
    return "persists" if (o["C0"] > 0) == (o["TE"] > 0) else "reverses"

print("| model | readout | TE [95% CI] | C(0) [95% CI] | status |")
print("|---|---|---|---|---|")
count = {}
for m, v in S.items():
    for ro, o in v["readouts"].items():
        b = o["B"]
        s = status(b)
        count.setdefault(NAMES.get(m, m), []).append(s)
        print(f"| {NAMES.get(m, m)} | {ro} | {b['TE']:+.3f} [{b['TE_ci'][0]:+.3f}, {b['TE_ci'][1]:+.3f}] | "
              f"{b['C0']:+.3f} [{b['C0_ci'][0]:+.3f}, {b['C0_ci'][1]:+.3f}] | {s} |")
print()
for m, ss in count.items():
    print(f"- {m}: " + ", ".join(f"{k} {ss.count(k)}" for k in ("persists", "reverses", "not detected", "not identifiable")))

print()
for d in (0.05, 0.1, 0.2):
    print(f"delta {d}")
    for m, v in S.items():
        row = []
        for ro, o in v["readouts"].items():
            b = o["B"]
            s = 1 if b["TE"] > 0 else -1
            te = sorted(s * x for x in b["TE_ci"])
            c = sorted(s * x for x in b["C0_ci"])
            k = ("NI" if te[0] <= d else "P" if c[0] > d else "R" if c[1] < -d
                 else "0" if c[0] >= -d and c[1] <= d else "?")
            row.append(f"{ro}:{k}")
        print(f"  {NAMES.get(m, m):15s} " + " ".join(row))
