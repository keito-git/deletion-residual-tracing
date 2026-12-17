import json
import sys

S = [json.loads(x) for x in open(sys.argv[1]).read().splitlines()[1:]]
E = [json.loads(x) for x in open(sys.argv[2]).read().splitlines()[1:]]
MAP = {"own": "own", "0": "0", "drop:B": "drop:20", "keep:B": "keep:20", "drop:C": "drop:24", "keep:C": "keep:24"}
worst = 0.0
for s, e in zip(S, E):
    assert s["i"] == e["i"]
    for ro in s["lp"]:
        for c, ce in MAP.items():
            for h in s["lp"][ro][c]:
                worst = max(worst, max(abs(x - y) for x, y in zip(s["lp"][ro][c][h], e["lp"][ro][ce][h])))
print("max |diff|", worst)
sys.exit(0 if worst <= 1e-3 else 1)
