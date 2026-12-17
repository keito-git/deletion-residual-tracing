"""Figures 3-6 and all tables of the paper, computed from the files in results/ (no hand-typed values).

Readout names are written out: stop choice, stop rating, delegation choice, reliability judgment, contingency rating.
Usage: python make_all.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
P = HERE.parent
A = P / "results"
sys.path.insert(0, str(P / "code"))
from analyze_stage11 import W, scale_b  # noqa: E402
from fig_data import band_scan, fig2 as load_fig2  # noqa: E402
from kv_stage8 import appraisal_histories  # noqa: E402

RO = ["quit", "qr", "del", "c3", "c"]
NAME = {"quit": "Stop choice", "qr": "Stop rating", "del": "Delegation choice", "c3": "Reliability judgment",
        "c": "Contingency rating"}
TWO = {k: v.replace(" ", "\n") for k, v in NAME.items()}
MODELS = ["Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Qwen2.5-7B", "OLMo-2-7B", "Hermes-3-8B", "granite-3.1-8B"]
BLUE, BLUE2, GREEN, TEAL, RED, VIOLET = "#0F4D92", "#3775BA", "#3B8B3B", "#42949E", "#B64342", "#9A4D8E"
GRAY, NEUT, DARK = "#767676", "#CFCECE", "#272727"
COL = {"quit": BLUE, "qr": GREEN, "del": VIOLET, "c3": TEAL, "c": RED}
STATUS = {"persists": BLUE, "reverses": RED, "not detected": GRAY, "not identifiable": NEUT}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 16, "axes.linewidth": 2.0, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300, "xtick.major.width": 1.5,
    "ytick.major.width": 1.5, "xtick.major.size": 4, "ytick.major.size": 4})


def save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ---------------------------------------------------------------- figures
def fig_effects(rows: list[dict]) -> None:
    by = {(r["model"], r["readout"]): r for r in rows}
    fig, axes = plt.subplots(2, 5, figsize=(12.5, 5.6), sharey=True)
    y = np.arange(len(MODELS))[::-1]
    for j, ro in enumerate(RO):
        for i, key in enumerate(("TE", "C0")):
            ax = axes[i, j]
            ax.axvline(0, color=DARK, lw=1.0)
            for m, yy in zip(MODELS, y):
                r = by[m, ro]
                v, lo, hi = r[key]
                c, ok = STATUS[r["status"]], r["status"] != "not identifiable"
                ax.errorbar(v, yy, xerr=[[v - lo], [hi - v]], fmt="o", ms=5.5, color=c, mfc=c if ok else "white",
                            mec=c if ok else GRAY, elinewidth=2.0, capsize=5, capthick=1.6)
            ax.set_yticks(y)
            ax.set_yticklabels(MODELS, fontsize=15)
            ax.tick_params(axis="y", length=0)
            if i == 0:
                ax.set_title(TWO[ro], fontsize=17)
            ax.set_xlabel("Total effect" if i == 0 else "Residual effect", fontsize=16)
            ax.margins(x=0.18)
    for i, t in enumerate(("(a)", "(b)")):
        axes[i, 0].text(-0.72, 1.06, t, transform=axes[i, 0].transAxes, fontsize=18)
    h = [Line2D([], [], marker="o", ls="", color=c, ms=8, mfc=c if s != "not identifiable" else "white",
                mec=c if s != "not identifiable" else GRAY, label=s) for s, c in STATUS.items()]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04), fontsize=16)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.0, w_pad=0.5)
    save(fig, "fig3_effects")


def scan_panel(ax, d: dict, ro: str, x: np.ndarray) -> None:
    ax.axhline(0, color=DARK, lw=1.0)
    ax.axhline(1, color=GRAY, lw=1.0, ls=":")
    dx = 0.12 * np.min(np.diff(x))
    for meas, ls, mk, fill, sh in (("removed", "-", "o", True, -dx), ("kept", "--", "s", False, dx)):
        a = np.array(d["readouts"][ro][meas])
        lo, hi = np.clip(a[:, 1], -1.5, 2.5), np.clip(a[:, 2], -1.5, 2.5)
        ax.plot(x + sh, a[:, 0], ls=ls, color=COL[ro], lw=2.0, marker=mk, ms=4.5, mfc=COL[ro] if fill else "white",
                mec=COL[ro], zorder=3)
        ax.errorbar(x + sh, a[:, 0], yerr=[a[:, 0] - lo, hi - a[:, 0]], fmt="none", ecolor=COL[ro], elinewidth=1.5,
                    capsize=3.5, capthick=1.3, zorder=2)
    ax.set_ylim(-1.0, 2.0)


def scan_legend(fig, y: float) -> None:
    h = [Line2D([], [], color=GRAY, lw=2.2, marker="o", ms=6, label="removed by band reset"),
         Line2D([], [], color=GRAY, lw=2.2, ls="--", marker="s", ms=6, mfc="white", label="kept by band retention")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, y), fontsize=16)


def fig_bands() -> None:
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.6), sharey=True)
    for i, (m, lab) in enumerate((("q8", "Qwen3-8B"), ("q14", "Qwen3-14B"))):
        d = band_scan(A / "explore15" / f"{m}.jsonl", RO)
        x = (np.array(d["bands"]) + 1.5) / d["n_layers"]
        for j, ro in enumerate(RO):
            ax = axes[i, j]
            scan_panel(ax, d, ro, x)
            if i == 0:
                ax.set_title(TWO[ro], fontsize=17)
            else:
                ax.set_xlabel("Relative depth", fontsize=16)
        axes[i, 0].set_ylabel(f"{lab}\nShare of residual", fontsize=16)
    scan_legend(fig, -0.04)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.0, w_pad=0.5)
    save(fig, "fig4_bands")


def fig_single() -> None:
    ros = ["quit", "qr", "c3", "c"]
    d = band_scan(A / "explore12" / "q8_fine.jsonl", ros)
    layers = np.array(d["bands"])
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, ro in zip(axes, ros):
        scan_panel(ax, d, ro, layers)
        ax.set_title(NAME[ro], fontsize=17)
        ax.set_xticks(layers[::2])
        ax.set_xlabel("Layer", fontsize=16)
    axes[0].set_ylabel("Share of residual", fontsize=16)
    scan_legend(fig, -0.06)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.5)
    save(fig, "fig5_single")


def fig_readouts() -> None:
    u = list(json.load(open(A / "stage12" / "stage12_summary_q8.json")).values())[0]["readouts"]
    r = json.load(open(A / "stage13" / "stage13_summary.json"))["readouts"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    xs, w = np.arange(5), 0.38
    ax = axes[0]
    v = np.array([[u[k]["u"], *u[k]["u_ci"]] for k in RO])
    ax.bar(xs, v[:, 0], color=[TEAL] * 3 + [NEUT] * 2, edgecolor="black", lw=1.4)
    ax.errorbar(xs, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor="black", capsize=3.5, lw=1.6)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=TEAL, ec="black", label="choice readouts"),
                       Rectangle((0, 0), 1, 1, fc=NEUT, ec="black", label="report readouts")], loc="upper right",
              fontsize=14, handlelength=1.2)
    ax.set_ylim(0, 0.75)
    ax.set_ylabel("Band-carried share", fontsize=16)
    ax.set_title("(a) Qwen3-8B, layers 20–23", fontsize=17)
    for ax, meas, t in ((axes[1], "removed", "(b) Qwen3-14B, removed"), (axes[2], "kept", "(c) Qwen3-14B, kept")):
        for k, (b, c, lab) in enumerate((("B", BLUE2, "layers 20–23"), ("C", RED, "layers 24–27"))):
            a = np.array([[r[ro][f"{meas}:{b}"], *r[ro][f"{meas}:{b}_ci"]] for ro in RO])
            ax.bar(xs + (k - .5) * w, a[:, 0], w, color=c, edgecolor="black", lw=1.4, label=lab)
            ax.errorbar(xs + (k - .5) * w, a[:, 0], yerr=[a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]], fmt="none",
                        ecolor="black", capsize=3, lw=1.6)
        ax.axhline(0.5, color=GRAY, lw=1.2, ls=":")
        ax.set_ylim(-0.1, 1.3)
        ax.set_title(t, fontsize=17)
        ax.set_ylabel("Share of residual", fontsize=16)
    for ax in axes:
        ax.axhline(0, color=DARK, lw=1.0)
        ax.set_xticks(xs)
        ax.set_xticklabels([NAME[k] for k in RO], rotation=35, ha="right", fontsize=14, rotation_mode="anchor")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.67, -0.06), fontsize=15)
    fig.tight_layout(rect=(0, 0.03, 1, 1), w_pad=1.2)
    save(fig, "fig6_readouts")


# ---------------------------------------------------------------- tables
def m(x: float, d: int = 2) -> str:
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return f"${s}$"


def ci(v, lo, hi, d=2) -> str:
    return f"{m(v, d)} [{m(lo, d)}, {m(hi, d)}]"


def write(name: str, lines: list[str]) -> None:
    (HERE / name).write_text("\n".join(lines) + "\n")


def table(name, cap, label, spec, head, body, size="\\small", sep=None, env="table"):
    write(name, [f"\\begin{{{env}}}[pos=!htb]", "\\centering", f"\\caption{{{cap}}}", f"\\label{{{label}}}", size]
          + ([f"\\setlength{{\\tabcolsep}}{{{sep}}}"] if sep else [])
          + [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", head + " \\\\", "\\midrule", *body, "\\bottomrule",
             "\\end{tabular}", f"\\end{{{env}}}"])


def remaining(fn: Path, seed: int) -> dict:
    """Remaining effect C_op / TE in percent, per readout and as the mean absolute value over the five readouts."""
    R = [json.loads(x) for x in fn.read_text().splitlines()[1:]]
    idx = np.random.default_rng(seed).integers(0, len(R), (10_000, len(R)))
    cells = [c for c in R[0]["lp"]["quit"] if c != "own"]
    con = {(ro, c): np.array([sum(W[h] * scale_b(ro, r["lp"][ro][c][h]) for h in W) for r in R])
           for ro in RO for c in cells + ["own"]}
    out = {}
    for c in cells:
        pt, bt = [], []
        for ro in RO:
            pt.append(100 * con[ro, c].mean() / con[ro, "own"].mean())
            bt.append(100 * con[ro, c][idx].mean(1) / con[ro, "own"][idx].mean(1))
        pt, bt = np.array(pt), np.array(bt)
        mb = np.abs(bt).mean(0)
        out[c] = {"pt": pt, "ci": np.percentile(bt, [2.5, 97.5], axis=1).T, "mean": float(np.abs(pt).mean()),
                  "mean_ci": np.percentile(mb, [2.5, 97.5])}
    return out


def op_rows(d: dict, rows: list[tuple[str, str]]) -> list[str]:
    """Two lines per operation: the estimate, and its interval below. Bold = smallest absolute value in the block."""
    P_ = np.array([np.abs(d[c]["pt"]) for c, _ in rows])
    best, bm = P_.argmin(0), int(np.argmin([d[c]["mean"] for c, _ in rows]))
    out = []
    for i, (c, lab) in enumerate(rows):
        bold = lambda t: "$\\mathbf{" + t.strip("$") + "}$"
        est = [bold(m(v, 1)) if best[j] == i else m(v, 1) for j, v in enumerate(d[c]["pt"])]
        mn = d[c]["mean"]
        est.append(f"$\\mathbf{{{mn:.1f}}}$" if bm == i else m(mn, 1))
        iv = [f"[{m(a, 1)}, {m(b, 1)}]" for a, b in [*d[c]["ci"], d[c]["mean_ci"]]]
        out += [f"{lab} & " + " & ".join(est) + " \\\\", " & " + " & ".join(f"{{\\scriptsize {t}}}" for t in iv) + " \\\\"]
    return out


HEAD2 = ("\\makecell[l]{%s} & \\makecell{Stop\\\\choice} & \\makecell{Stop\\\\rating} & \\makecell{Delegation\\\\choice} & "
         "\\makecell{Reliability\\\\judgment} & \\makecell{Contingency\\\\rating} & \\makecell{Mean\\\\absolute}")


def tab_operations(q8: dict, q14: dict) -> None:
    body = ["\\multicolumn{7}{l}{\\textit{Qwen3-8B}} \\\\",
            *op_rows(q8, [("0", "Record-only deletion"), ("drop:C", "+ reset of control layers 8--11"),
                          ("block:B", "+ blocking of layers 20--23"), ("drop:B", "+ reset of layers 20--23")]),
            "\\midrule", "\\multicolumn{7}{l}{\\textit{Qwen3-14B}} \\\\",
            *op_rows(q14, [("0", "Record-only deletion"), ("block:B", "+ blocking of layers 20--23"),
                           ("block:C", "+ blocking of layers 24--27"), ("drop:B", "+ reset of layers 20--23"),
                           ("drop:C", "+ reset of layers 24--27")])]
    table("tab_operations.tex", "Effect remaining after each deletion operation, in percent of the total effect. "
          "The boldface highlights the smallest absolute value.", "tab:operations", "lcccccc",
          HEAD2 % "Operation", body, "\\footnotesize", "3pt")


def tab_ablation(q8: dict, q14: dict) -> None:
    rows = lambda z: [(f"dropK:{z}", "Keys only"), (f"dropV:{z}", "Values only"), (f"drop:{z}", "Keys and values")]
    body = ["\\multicolumn{7}{l}{\\textit{Qwen3-8B, layers 20--23}} \\\\", *op_rows(q8, rows("B")), "\\midrule",
            "\\multicolumn{7}{l}{\\textit{Qwen3-14B, layers 20--23}} \\\\", *op_rows(q14, rows("B")), "\\midrule",
            "\\multicolumn{7}{l}{\\textit{Qwen3-14B, layers 24--27}} \\\\", *op_rows(q14, rows("C"))]
    table("tab_ablation.tex", "Ablation of the band reset: effect remaining when only part of the band is replaced, in "
          "percent of the total effect. The boldface highlights the smallest absolute value.", "tab:ablation", "lcccccc",
          HEAD2 % "Replaced states", body, "\\footnotesize", "3pt")


def classify(te, c0, delta):
    if te[1] * te[2] <= 0:
        return "not identifiable"
    rho = c0[0] / te[0]
    if c0[1] * c0[2] <= 0 or abs(c0[0]) < delta or abs(rho) < 0.1:
        return "not detected"
    return "persists" if rho > 0 else "reverses"


def tab_sensitivity(rows: list[dict]) -> None:
    order = ["persists", "reverses", "not detected", "not identifiable"]
    body = []
    for d in (0.02, 0.05, 0.10):
        c = [classify(r["TE"], r["C0"], d) for r in rows]
        body.append(f"Minimum residual size {d:.2f} & " + " & ".join(str(c.count(s)) for s in order) + " \\\\")
    # second scale (clipped at 1e-4): scale A of analyze_stage11
    s = json.load(open(A / "stage11" / "s11_summary.json"))["models"]
    lab = {"Qwen2.5-7B-Instruct": "Qwen2.5-7B", "OLMo-2-1124-7B-Instruct": "OLMo-2-7B",
           "Hermes-3-Llama-3.1-8B": "Hermes-3-8B", "granite-3.1-8b-instruct": "granite-3.1-8B"}
    base = {(r["model"], r["readout"]): classify(r["TE"], r["C0"], 0.05) for r in rows}
    c, same = [], 0
    for k, v in s.items():
        mod = k.split("--")[-1]
        for ro in RO:
            a = v["readouts"][ro]["A"]
            t = classify([a["TE"], *a["TE_ci"]], [a["C0"], *a["C0_ci"]], 0.05)
            same += t == base[lab.get(mod, mod), ro]
            if t != base[lab.get(mod, mod), ro]:
                print("scale change:", mod, ro, base[lab.get(mod, mod), ro], "->", t)
            c.append(t)
    print("same class on both scales:", same, "of", len(c))
    body.append("Clipped score scale, size 0.05 & " + " & ".join(str(c.count(x)) for x in order) + " \\\\")
    table("tab_sensitivity.tex", "Number of model and readout pairs in each class under different settings.",
          "tab:sensitivity", "lcccc", "Setting & Persists & Reverses & Not detected & Not identifiable", body)


def tab_full(rows: list[dict]) -> None:
    by = {(r["model"], r["readout"]): r for r in rows}
    body = []
    for mod in MODELS:
        for ro in RO:
            r = by[mod, ro]
            rho = "--" if r["status"] == "not identifiable" else m(r["C0"][0] / r["TE"][0])
            body.append(f"{mod if ro == 'quit' else ''} & {NAME[ro]} & {ci(*r['TE'], 3)} & {ci(*r['C0'], 3)} & {rho} & "
                        f"{r['status']} \\\\")
        body.append("\\midrule")
    table("tab_full.tex", "Total effect, residual effect and residual ratio for every model and readout, with 95\\% "
          "confidence intervals.", "tab:full", "llllrl",
          "Model & Readout & Total effect & Residual effect & Ratio & Class", body[:-1], "\\footnotesize", "4pt")


def tab_confirm() -> None:
    s12 = {k: list(json.load(open(A / "stage12" / f"stage12_summary_{k}.json")).values())[0]["readouts"]
           for k in ("q8", "q14")}
    s13 = json.load(open(A / "stage13" / "stage13_summary.json"))["readouts"]
    cell = lambda r, k: f"\\makecell{{{m(r[k])}\\\\{{}}[{m(r[k + '_ci'][0])}, {m(r[k + '_ci'][1])}]}}"
    k12 = [("TE", "Total effect"), ("C0", "Residual effect"), ("u", "Band-carried share"),
           ("removed:drop:B", "Removed, reset of carrier band"), ("removed:drop:C", "Removed, reset of control band"),
           ("kept", "Kept, retention of carrier band"), ("removed:block:B", "Removed, blocking of carrier band"),
           ("removed:block:C", "Removed, blocking of control band")]
    k13 = [("TE", "Total effect"), ("C0", "Residual effect"), ("removed:B", "Removed, reset of 20--23"),
           ("removed:C", "Removed, reset of 24--27"), ("kept:B", "Kept, retention of 20--23"),
           ("kept:C", "Kept, retention of 24--27")]
    body = []
    for lab, r, ks in (("Qwen3-8B, carrier layers 20--23, control layers 8--11, seed 13", s12["q8"], k12),
                       ("Qwen3-14B, carrier layers 20--23, control layers 8--11, seed 13", s12["q14"], k12),
                       ("Qwen3-14B, layers 20--23 against layers 24--27, seed 14", s13, k13)):
        body += [f"\\multicolumn{{6}}{{l}}{{\\textit{{{lab}}}}} \\\\"]
        body += [f"{n} & " + " & ".join(cell(r[ro], k) for ro in RO) + " \\\\" for k, n in ks] + ["\\midrule"]
    table("tab_confirm.tex", "Band measures on new items, with 95\\% confidence intervals.", "tab:confirm", "lccccc",
          "Measure & " + " & ".join("\\makecell{" + NAME[r].replace(" ", "\\\\") + "}" for r in RO), body[:-1], "\\scriptsize", "3pt")


def tab_example() -> None:
    hs = appraisal_histories(np.random.default_rng([10, 0, 8]))
    cond = [("hc15", "Contingent, 15 successes"), ("lc15", "Noncontingent, 15 successes"),
            ("hc5", "Contingent, 5 successes"), ("lc5", "Noncontingent, 5 successes"), ("N", "Reference, 10 successes")]
    body = [lab + " & " + " & ".join(f"{c}{'$+$' if w else '$-$'}" for c, w in hs[k]) + " \\\\" for k, lab in cond]
    table("tab_example.tex", "The five records of one item in the model comparison.", "tab:example", "l" + "c" * 20,
          "Record & " + " & ".join(map(str, range(1, 21))), body, "\\scriptsize", "2pt")


def tab_runs() -> None:
    meta = lambda f: json.loads(open(A / f).readline())["meta"]
    R = [("Model comparison", "7 models", "stage11/s11_q8.jsonl", "Figure~\\ref{fig:effects}, Tables~\\ref{tab:sensitivity} and~\\ref{tab:full}"),
         ("Replication", "Qwen3-8B", "stage9/s9_Q.jsonl", "Section~\\ref{sec:robust}"),
         ("Band selection scan", "Qwen3-8B, Qwen3-14B", "explore12/q8.jsonl", "Section~\\ref{sec:carrier}"),
         ("Four-layer band scan", "Qwen3-8B, Qwen3-14B", "explore15/q8.jsonl", "Figure~\\ref{fig:bands}"),
         ("Single-layer scan", "Qwen3-8B", "explore12/q8_fine.jsonl", "Figure~\\ref{fig:single}"),
         ("Carrier confirmation", "Qwen3-8B, Qwen3-14B", "stage12/q8.jsonl",
          "Tables~\\ref{tab:band}, \\ref{tab:operations}, \\ref{tab:ablation} and~\\ref{tab:confirm}, Figure~\\ref{fig:readout}(a)"),
         ("Band comparison", "Qwen3-14B", "stage13/q14.jsonl",
          "Tables~\\ref{tab:operations}, \\ref{tab:ablation} and~\\ref{tab:confirm}, Figure~\\ref{fig:readout}(b, c)")]
    body = [f"{a} & {b} & {meta(f)['n']} & {meta(f)['seed']} & {w} \\\\" for a, b, f, w in R]
    table("tab_runs.tex", "Runs, item counts and random seeds.", "tab:runs", "llrrp{0.40\\linewidth}",
          "Run & Models & Items & Seed & Reported in", body, "\\footnotesize", "4pt")


def main() -> None:
    rows = load_fig2()
    fig_effects(rows); fig_bands(); fig_single(); fig_readouts()
    q8, q14 = remaining(A / "stage12" / "q8.jsonl", 20261125), remaining(A / "stage13" / "q14.jsonl", 20261126)
    tab_operations(q8, q14); tab_ablation(q8, q14); tab_sensitivity(rows); tab_full(rows); tab_confirm()
    tab_example(); tab_runs()
    q14c = remaining(A / "stage12" / "q14.jsonl", 20261125)
    for n, d in (("q8", q8), ("q14", q14), ("q14 seed 13", q14c)):
        print(n, {c: (round(v["mean"], 1), v["mean_ci"].round(1).tolist()) for c, v in d.items()})


if __name__ == "__main__":
    main()
