"""Draw the two result figures of the main article from the result tables.

    python figures.py [output_dir]

rq3-headroom.pdf  thresholds and hindsight ceilings on the five fixed common-pool rankings
                  (fixed-rankings/headroom.csv)
rq4-split.pdf     ranking and length parts of CALITRA's lead in mean query F1
                  (fixed-rankings/gain-split.csv and ../native-pools/results/gain-split.csv)

All values are project-equal means over the thirteen class projects.
"""
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
COMMON = HERE / "fixed-rankings"
NATIVE = HERE.parent / "native-pools" / "results"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
OUT.mkdir(parents=True, exist_ok=True)

INK, GREY, MID, LIGHT, DARK, VERM = "#20252B", "#6A7079", "#8D95A0", "#C3CAD2", "#2F3B4B", "#D24A2C"
have = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in have), "sans-serif")
mpl.rcParams.update({
    "font.family": FONT, "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 8, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "xtick.major.size": 3, "xtick.direction": "out",
    "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic",
    "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def headroom():
    table = pd.read_csv(COMMON / "headroom.csv")
    rows = [("Seven", "CALITRA"), ("Enriched", "Enriched hybrid"), ("Source", "Source hybrid"),
            ("Jina", "Jina"), ("BM25", "BM25")]
    no_labels = ["hier_em", "fixed", "interior", "query_em", "gap"]
    source_labels = ["prior_ef1", "transfer", "transfer_k", "cal_ef1", "cal_thr"]
    fig, ax = plt.subplots(figsize=(5.4, 2.35))
    for i, (key, _) in enumerate(rows):
        y = len(rows) - 1 - i
        v = table[table.scorer == key].set_index("rule").f1
        rules = v[["em"] + no_labels + source_labels]
        best = rules.max()
        ax.hlines(y, rules.min(), best, color=LIGHT, lw=0.8, zorder=1)
        ax.hlines(y, best, v["oracle"], color=VERM, lw=1.1, zorder=1)
        ax.plot(v[no_labels], [y] * len(no_labels), "|", color=MID, ms=8, mew=1.1, zorder=3)
        ax.plot(v[source_labels], [y] * len(source_labels), "|", color=DARK, ms=8, mew=1.1, zorder=4)
        ax.plot(v["em"], y, "o", color=DARK, ms=4.2, zorder=5)
        ax.plot(v["best_k"], y, "^", mfc="white", mec=DARK, mew=0.9, ms=5, zorder=5)
        ax.plot(v["best_cut"], y, "s", mfc="white", mec=DARK, mew=0.9, ms=4.6, zorder=5)
        ax.plot(v["oracle"], y, "o", mfc="white", mec=VERM, mew=1.3, ms=6, zorder=5)
        if key == "Seven":
            ax.annotate(f"{best:.3f}", (best, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7, color=INK)
            ax.annotate(f"{v['oracle']:.3f}", (v["oracle"], y), xytext=(7, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=7, color=VERM)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([name for _, name in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.35)
    ax.set_xlim(0.06, 0.46)
    ax.set_xticks([0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel("Mean query $F_1$")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", pad=6)
    handles = [
        Line2D([], [], marker="o", ls="", color=DARK, ms=4.2, label="Project EM"),
        Line2D([], [], marker="|", ls="", color=MID, ms=8, mew=1.1, label="Other rule, no labels"),
        Line2D([], [], marker="|", ls="", color=DARK, ms=8, mew=1.1, label="Rule, source labels"),
        Line2D([], [], marker="^", ls="", mfc="white", mec=DARK, mew=0.9, ms=5, label="Best uniform depth"),
        Line2D([], [], marker="s", ls="", mfc="white", mec=DARK, mew=0.9, ms=4.6, label="Best project cutoff"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=VERM, mew=1.3, ms=6, label="Best prefix per query"),
        Line2D([], [], color=VERM, lw=1.1, label="Unrecovered headroom"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 1.0), ncol=4, handletextpad=0.5,
               columnspacing=1.0, borderaxespad=0.2, labelspacing=0.5, handlelength=1.4)
    fig.subplots_adjust(left=0.19, right=0.975, top=0.80, bottom=0.185)
    fig.savefig(OUT / "rq3-headroom.pdf")
    plt.close(fig)


def split():
    stops = [("fixed", "Fixed cutoff 0.60"), ("em", "Project EM"), ("transfer", "Transferred cutoff"),
             ("transfer_k", "Transferred Top-$k$")]
    comparators = [("BM25", "BM25"), ("Jina", "Jina"), ("Source", "Source hybrid"), ("Enriched", "Enriched hybrid")]
    settings = [(pd.read_csv(COMMON / "gain-split.csv"), "Common pool"),
                (pd.read_csv(NATIVE / "gain-split.csv"), "Native inputs")]
    fig, axes = plt.subplots(2, 4, figsize=(5.4, 2.55), sharex=True, sharey=True)
    for r, (table, setting) in enumerate(settings):
        for c, (stop, stop_name) in enumerate(stops):
            ax = axes[r, c]
            ax.axvline(0, color=MID, lw=0.6, zorder=1)
            for j, (key, _) in enumerate(comparators):
                y = len(comparators) - 1 - j
                row = table[(table.stop == stop) & (table.scorer_a == key) & (table.scorer_b == "Seven")].iloc[0]
                ranking, length = -row.ranking_part, -row.length_part      # CALITRA minus the comparator
                ax.barh(y, ranking, height=0.58, color=DARK, lw=0, zorder=3)
                ax.barh(y, length, left=ranking if (ranking >= 0 and length >= 0) else 0, height=0.58,
                        color=VERM, lw=0, zorder=3)
            ax.set_xlim(-0.02, 0.17)
            ax.set_ylim(-0.6, len(comparators) - 0.4)
            ax.set_xticks([0, 0.05, 0.10, 0.15])
            ax.set_xticklabels(["0", "0.05", "0.10", "0.15"])
            ax.xaxis.grid(True, color="#E4E7EA", lw=0.5, zorder=0)
            ax.set_axisbelow(True)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", pad=4)
            if r == 0:
                ax.set_title(stop_name, pad=5)
        axes[r, 0].set_yticks(range(len(comparators)))
        axes[r, 0].set_yticklabels([name for _, name in comparators][::-1])
        axes[r, 3].annotate(setting, (1.04, 0.5), xycoords="axes fraction", rotation=270, ha="left", va="center",
                            fontsize=8, color=GREY)
    fig.supxlabel("CALITRA's lead in mean query $F_1$", fontsize=8, y=0.015)
    fig.legend(handles=[Patch(color=DARK, label="Ranking part"), Patch(color=VERM, label="Length part")],
               loc="upper left", bbox_to_anchor=(0.012, 1.0), ncol=2, handlelength=1.1, handleheight=0.8,
               columnspacing=1.6, borderaxespad=0.2)
    fig.subplots_adjust(left=0.165, right=0.955, top=0.80, bottom=0.185, wspace=0.14, hspace=0.22)
    fig.savefig(OUT / "rq4-split.pdf")
    plt.close(fig)


if __name__ == "__main__":
    headroom()
    split()
    print("wrote", OUT / "rq3-headroom.pdf", "and", OUT / "rq4-split.pdf")
