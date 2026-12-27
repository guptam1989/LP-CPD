"""Paper figures, generated only from result files in results/ (no number is typed by hand).

fig_fa_real.pdf     realised block false-alarm rate on real change-free data (fa_validity.json)
fig_hazard.pdf      hazard of the first false alarm vs block index, with r/(m+t) (theory_v3.json)
fig_adaptivity.pdf  detection within one window vs change size, single channels vs unions (theory_v2.json)
fig_dependence.pdf  block false-alarm rate under AR(phi) dependence, contiguous vs gapped calibration (theory_v4.json)
fig_cd.pdf          average F1 rank of the online families with the Nemenyi critical difference (nested_bench_*.json)

Style: fixed categorical slot order (validated default palette), 2px lines, hairline solid grid, reference lines dashed
in the secondary ink, legends for >= 2 series, text in text inks only.

usage: python make_figures.py [fa hazard adaptivity dependence cd]   (default: all whose inputs exist)
"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
OUT = "figures"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.5, "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round", "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42,
})
REF = dict(color=INK2, lw=1.1, ls=(0, (4, 3)), zorder=1)  # reference line: dashed, secondary ink
DOT = dict(ms=5, mec="white", mew=1.0)                    # markers with a surface ring


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".pdf"))


# ------------------------------------------------------------------ 1. real change-free data
def fig_fa():
    T = json.load(open("results/fa_validity.json"))
    get = lambda m, r: next((t for t in T if t["method"] == m and t["rule"] == r), None)
    lp = "lp-rf" if get("lp-rf", "conf0.05") else "lp"
    rows = [(f"LP-CPD", lp, "conf0.05", None), ("NEWMA", "newma", "conf0.05", None), ("MMD scan", "mmd", "conf0.05", None),
            ("BOCPD", "bocpd", "conf0.05", "classic"), ("PCA T²/SPE", "pca", "conf0.05", "classic"),
            ("MEWMA", "mewma", "conf0.05", None), ("SWCPD", "swcpd", None, "swcpd-q0.05"),
            ("ICM", "icm", "conf0.05", "arl0.05"), ("CAE", "ae", "conf0.05", None)]
    n = len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 0.22 * n + 0.4), sharey=True)
    for ax, ds, title in zip(axes, ("skabfree", "tep"), ("SKAB, anomaly-free stream", "TEP, normal operation")):
        y = np.arange(n)[::-1].astype(float)
        for yi, (lab, m, conf, own) in zip(y, rows):
            c = get(m, conf) if conf else None
            o = get(m, own) if own else None
            if c and ds in c:  # conformal rule on the upper sub-row, the detector's own rule on the lower one
                ax.plot(c[ds][0], yi + 0.17, "o", color=SLOT[0], **DOT, zorder=3)
            if o and ds in o:
                ax.plot(o[ds][0], yi - 0.17, "s", color=SLOT[1], **DOT, zorder=3)
        ax.axvline(0.05, **REF)
        ax.text(0.05, n - 0.42, "  α = 0.05", color=INK2, fontsize=6.5, va="center", ha="left")
        ax.set_yticks(y, [r[0] for r in rows]); ax.set_ylim(-0.6, n - 0.15)
        ax.set_xlim(0, None)
        ax.set_title(title, loc="left")
        ax.set_xlabel("block false-alarm rate")
        ax.grid(axis="y", visible=False)
    h = [plt.Line2D([], [], marker="o", ls="", color=SLOT[0], **DOT), plt.Line2D([], [], marker="s", ls="", color=SLOT[1], **DOT)]
    fig.legend(h, ["block-max conformal, α = 0.05",
                   "own rule: PCA 99% limits, BOCPD P(change) > 0.5, SWCPD q = 0.05, ICM log(B/α)"],
               loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2)
    save(fig, "fig_fa_real")


# ------------------------------------------------------------------ 2. hazard (Proposition 6)
def fig_hazard():
    from scipy.special import betaln
    res = json.load(open("results/theory_v3.json"))
    m, a = 200, 0.05
    bins = [(1, 1), (2, 5), (6, 10), (11, 20), (21, 40), (41, 80), (81, 150)]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.3), sharey=True)
    for ax, mode, title in zip(axes, ("gapped", "contig"),
                               ("i.i.d. test blocks (every other block)", "contiguous test blocks")):
        for si, (name, K) in enumerate((("sw", 1), ("union3", 3))):
            T = []
            for sd in res.values():
                ix = [i // 2 for i in sd[name] if i % 2 == 0] if mode == "gapped" else sd[name]
                T.append(ix[0] + 1 if ix else np.inf)
            T = np.array(T, float)
            xs, hz, lo, hi = [], [], [], []
            for b0, b1 in bins:
                ts = np.arange(b0, b1 + 1)
                ev = sum(np.sum(T == t) for t in ts); risk = sum(np.sum(T >= t) for t in ts)
                if risk < 30:
                    continue
                p = ev / risk
                se = np.sqrt(max(p * (1 - p), 1e-12) / risk)
                xs.append(np.sqrt(b0 * b1)); hz.append(p); lo.append(p - 1.96 * se); hi.append(p + 1.96 * se)
            lab = "sw only (K = 1)" if K == 1 else "union of 3 channels"
            ax.errorbar(xs, hz, yerr=[np.array(hz) - lo, np.array(hi) - hz], fmt="o-", color=SLOT[si], lw=1.5,
                        elinewidth=0.8, capsize=0, label=lab, **DOT, zorder=3)
        k = int(np.ceil((m + 1) * (1 - a))); r = m + 1 - k
        t = np.arange(1, 151)
        ax.plot(t, r / (m + t), color=SLOT[0], lw=0.9, alpha=0.55, zorder=2, label=f"exact law r/(m+t), r = {r}, m = {m}")
        ax.axhline(a, **REF); ax.text(150, a, "α", color=INK2, fontsize=7, va="bottom", ha="right")
        ax.set_xscale("log"); ax.set_xlabel("test block t (log scale)"); ax.set_title(title, loc="left")
        ax.set_ylim(0, 0.075)
    axes[0].set_ylabel("P(first false alarm at t | none before)")
    axes[0].legend(loc="lower left")
    save(fig, "fig_hazard")


# ------------------------------------------------------------------ 3. adaptivity (Theorem 4)
def fig_adaptivity():
    res = json.load(open("results/theory_v2.json"))
    types = [("mean-dense", "dense mean\n(20 of 20 features)", "shift per feature"),
             ("mean-sparse", "sparse mean\n(2 of 20 features)", "shift per feature"),
             ("var", "variance\n(4 of 20 features)", "scale factor − 1"),
             ("corr", "correlation\n(5 pairs)", "correlation ρ")]
    singles = ("sw", "mean", "scale", "dep")
    W = 100

    def rate(typ, s, n):
        dl = np.array([x[4] for x in res if x[0] == typ and x[1] == s and x[2] == n])
        return np.mean((dl >= 0) & (dl <= W))

    fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.9), sharey=True)
    for ax, (typ, title, xl) in zip(axes, types):
        sizes = sorted({x[1] for x in res if x[0] == typ})
        # the oracle picks, per change type, the single channel with the highest mean detection rate
        best = max(singles, key=lambda n: np.mean([rate(typ, s, n) for s in sizes]))
        series = [("union4", "union of 4 channels (LP-CPD)", SLOT[0]),
                  (best, "best single channel for this type (oracle)", SLOT[1])]
        if best != "sw":
            series.append(("sw", "sw only (trimmed sliced-Wasserstein)", SLOT[2]))
        for n, lab, col in series:
            ax.plot(sizes, [rate(typ, s, n) for s in sizes], "o-", color=col, lw=1.5, label=lab, **DOT, zorder=3)
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.text(0.04, 0.96, f"oracle: {best}", transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=INK2)
        ax.set_xlabel(xl); ax.set_ylim(-0.03, 1.03); ax.set_xticks(sizes, [f"{s:g}" for s in sizes]); ax.margins(x=0.12)
    axes[0].set_ylabel(f"detected within\nw = {W} steps")
    fig.subplots_adjust(wspace=0.2)
    h = [plt.Line2D([], [], marker="o", color=c, lw=1.5, **DOT) for c in SLOT[:3]]
    fig.legend(h, ["union of 4 channels (LP-CPD)", "best single channel (oracle)", "sw only (trimmed sliced-Wasserstein)"],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    save(fig, "fig_adaptivity")


# ------------------------------------------------------------------ 4. dependence (Theorem 3)
def fig_dependence():
    res = json.load(open("results/theory_v4.json"))
    phis = sorted({v["phi"] for v in res})
    variants = [("contig", "contiguous blocks"), ("gap1", "gap of 1 block"), ("gap4", "gap of 4 blocks")]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.2), sharey=True)
    for ax, (name, title) in zip(axes, (("sw", "sw only (K = 1)"), ("union3", "union of 3 channels"))):
        x = np.arange(len(phis)); wbar = 0.24
        for vi, (v, lab) in enumerate(variants):
            vals = [np.mean([c["out"][f"{name}|{v}"][1] for c in res if c["phi"] == p]) for p in phis]
            ax.bar(x + (vi - 1) * (wbar + 0.02), vals, width=wbar, color=SLOT[vi], label=lab, zorder=3)
        ax.axhline(0.05, **REF); ax.text(len(phis) - 0.5, 0.05, "α", color=INK2, fontsize=7, va="bottom", ha="right")
        ax.set_xticks(x, [f"AR({p:g})" for p in phis]); ax.set_title(title, loc="left"); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("block false-alarm rate\n(independent test stream)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, ["calibration blocks contiguous", "separated by 1 block", "separated by 4 blocks"],
               loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    save(fig, "fig_dependence")


# ------------------------------------------------------------------ 5. critical difference
def fig_cd():
    dss = [(d, f"results/nested_bench_{d}{s}.json") for d, s in (("har", "_lprf"), ("hasc", "_lprf"), ("skab", "_lprf"))]
    dss = [(d, f if os.path.exists(f) else f.replace("_lprf", "")) for d, f in dss]
    dss = [(d, f) for d, f in dss if os.path.exists(f) and "_ranks" in json.load(open(f))["summary"]]
    label = {"lp": "LP-CPD", "swcpd": "SWCPD", "newma": "NEWMA", "mmd": "MMD scan", "pca": "PCA", "mewma": "MEWMA", "bocpd": "BOCPD",
             "icm": "ICM", "ae": "CAE"}
    fig, axes = plt.subplots(len(dss), 1, figsize=(5.4, 1.45 * len(dss)))
    axes = np.atleast_1d(axes)
    for ax, (ds, f) in zip(axes, dss):
        s = json.load(open(f))["summary"]
        ranks, cd = s["_ranks"], s["_cd"]
        k = len(ranks)
        items = sorted(ranks.items(), key=lambda t: t[1])           # best (lowest rank) first
        X = lambda r: 0.25 + 0.5 * (k - r) / (k - 1)                  # rank k at x=0.25, rank 1 at x=0.75
        rs = [r for _, r in items]
        cl, last_end = [], -1                                         # maximal groups with rank span < CD
        for i in range(k):
            j = i
            while j + 1 < k and rs[j + 1] - rs[i] < cd:
                j += 1
            if j > i and j > last_end:
                cl.append((rs[i], rs[j])); last_end = j
        ax.set_xlim(0, 1); ax.axis("off")
        ax.plot([X(k), X(1)], [0, 0], color=INK2, lw=0.8)
        for i in range(1, k + 1):
            ax.plot([X(i)] * 2, [0, 0.07], color=INK2, lw=0.8)
            ax.text(X(i), 0.11, str(i), ha="center", va="bottom", fontsize=6.5, color=INK2)
        for ci, (a0, a1) in enumerate(cl):                          # cliques just under the axis
            yy = -0.1 - 0.09 * ci
            ax.plot([X(a1) - 0.006, X(a0) + 0.006], [yy, yy], color=INK, lw=2.0, solid_capstyle="round", zorder=4)
        y0 = -0.1 - 0.09 * len(cl) - 0.08
        nb = (k + 1) // 2
        better, worse = items[:nb], items[nb:][::-1]                # better half labelled right, worse half left
        for side, grp in ((1, better), (-1, worse)):
            for j, (fam, r) in enumerate(grp):
                yy = y0 - 0.17 * j
                xe = 0.8 if side == 1 else 0.2
                emph = fam == "lp"
                col = INK if emph else INK2
                ax.plot([X(r), X(r), xe], [0, yy, yy], color=col, lw=0.9 if emph else 0.7, zorder=3)
                ax.text(xe + 0.01 * side, yy, f"{label[fam]}  {r:.2f}" if side == 1 else f"{r:.2f}  {label[fam]}",
                        ha="left" if side == 1 else "right", va="center", fontsize=7, color=INK,
                        fontweight="bold" if emph else "normal")
        ax.plot([X(1) - (X(1) - X(2)) * cd, X(1)], [0.42, 0.42], color=INK, lw=1.0)
        ax.plot([X(1) - (X(1) - X(2)) * cd] * 2, [0.39, 0.45], color=INK, lw=1.0)
        ax.plot([X(1)] * 2, [0.39, 0.45], color=INK, lw=1.0)
        ax.text(X(1) - (X(1) - X(2)) * cd / 2, 0.47, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
        ax.text(0.0, 0.42, f"{ds.upper()}  ({s['_n_series'] if '_n_series' in s else '?'} series)", ha="left",
                va="center", fontsize=7.5, color=INK, fontweight="bold")
        ax.set_ylim(y0 - 0.17 * max(len(better), len(worse)) + 0.05, 0.62)
    fig.subplots_adjust(hspace=0.25)
    save(fig, "fig_cd")


if __name__ == "__main__":
    want = sys.argv[1:] or ["fa", "hazard", "adaptivity", "dependence", "cd"]
    need = {"fa": "results/fa_validity.json", "hazard": "results/theory_v3.json", "adaptivity": "results/theory_v2.json",
            "dependence": "results/theory_v4.json", "cd": None}
    for w in want:
        if need[w] and not os.path.exists(need[w]):
            print(f"skip {w}: {need[w]} missing"); continue
        {"fa": fig_fa, "hazard": fig_hazard, "adaptivity": fig_adaptivity, "dependence": fig_dependence, "cd": fig_cd}[w]()
