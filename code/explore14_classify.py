from __future__ import annotations

import re
import sys
from collections import Counter

NUM = re.compile(r"[-+]?\d+\.\d+")

def cells(fn: str):
    for line in open(fn):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) >= 5 and re.match(r"[-+]\d", c[2]):
            te, tlo, thi = map(float, NUM.findall(c[2]))
            c0, clo, chi = map(float, NUM.findall(c[3]))
            yield c[0], c[1], te, tlo, thi, c0, clo, chi

def classify(te, tlo, thi, c0, clo, chi, delta):
    if tlo * thi <= 0:
        return "not identifiable", None
    rho = c0 / te
    if clo * chi <= 0 or abs(c0) < delta or abs(rho) < 0.1:
        return "not detected", rho
    return ("persists" if rho > 0 else "reverses"), rho

def main() -> None:
    rows = list(cells(sys.argv[1]))
    print("| model | readout | TE [95% CI] | C(0) [95% CI] | rho | status (delta 0.05) |")
    print("|---|---|---|---|---|---|")
    for m, ro, te, tlo, thi, c0, clo, chi in rows:
        s, rho = classify(te, tlo, thi, c0, clo, chi, 0.05)
        r = "" if rho is None else f"{rho:+.2f}"
        print(f"| {m} | {ro} | {te:+.3f} [{tlo:+.3f}, {thi:+.3f}] | {c0:+.3f} [{clo:+.3f}, {chi:+.3f}] | {r} | {s} |")
    for delta in (0.02, 0.05, 0.1):
        cnt = Counter(classify(*r[2:], delta)[0] for r in rows)
        print(f"\ndelta {delta}: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())))
        for m in dict.fromkeys(r[0] for r in rows):
            sub = Counter(classify(*r[2:], delta)[0] for r in rows if r[0] == m)
            print(f"- {m}: " + ", ".join(f"{k} {v}" for k, v in sorted(sub.items())))

if __name__ == "__main__":
    main()
