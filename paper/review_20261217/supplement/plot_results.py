"""Reproduce the manuscript plots from aggregate tables. No text or predictions needed."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 8.3, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False})
ink = "#122e42"
teal = "#006862"
orange = "#94420c"


def rows(name):
    with (HERE/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def matrix_figure(out):
    data = rows("confusion_by_seed.csv")
    labels = ("clean", "offensive", "hate")
    short = ("C", "O", "H")
    fig, axes = plt.subplots(2, 2, figsize=(5.1, 3.82))
    fig.subplots_adjust(left=.168, right=.995, bottom=.069, top=.85, hspace=.65, wspace=.53)
    cmap = LinearSegmentedColormap.from_list("rates", ["#f5f9fb", "#8bc9cf", "#063e52"])
    for ax,(src,dst),letter in zip(axes.flat, [("work","work"),("social","work"),
                                              ("social","social"),("work","social")],"abcd"):
        part = [r for r in data if (r["source"],r["destination"]) == (src,dst)]
        values, names = [], []
        for lab,ch in zip(labels,short):
            sub = [r for r in part if r["gold"] == lab]
            assert len(sub)==len({r["seed"] for r in sub})==5 and len({r["support"] for r in sub})==1
            n = int(sub[0]["support"])
            a = np.array([[int(r["pred_"+k]) for k in labels] for r in sub])
            assert (a.sum(1)==n).all()
            names.append(f"{ch} ({n:,})")
            values.append(a.mean(0)/n)
        grid = np.array(values)
        ax.pcolormesh(np.arange(4),np.arange(4),grid,cmap=cmap,vmin=0,vmax=1,edgecolors="white",linewidth=1)
        ax.invert_yaxis()
        ax.set_xticks(np.arange(3)+.5,short)
        ax.xaxis.tick_top()
        ax.set_yticks(np.arange(3)+.5,names)
        ax.tick_params(length=0,pad=3,labelsize=8.1)
        for spine in ax.spines.values():
            spine.set_visible(False)
        names = {"work":"Work", "social":"Social"}
        ax.set_title(f"({letter})  {names[src]} → {names[dst]}",fontsize=8.7,weight="bold",pad=6,color=ink)
        for (i,j),v in np.ndenumerate(grid):
            ax.text(j+.5,i+.5,f"{v*100:.1f}",va="center",ha="center",
                    color="white" if v>.705 else "#091820",weight="bold" if i==j else "normal")
    fig.savefig(out/"Fig2.pdf",bbox_inches="tight",pad_inches=.03)
    plt.close(fig)


def benefits_figure(out):
    labels = {"phobert_pac":"PAC alone","phobert_linear":"Linear alone",
              "xlmr_large_linear":"XLM-R alone","phobert_linear_20_replace":"Replace (20%)",
              "bernoulli_20_soft":"Random (~20%)","phobert_pac_20_soft":"PAC gate (20%)",
              "full_fusion":"Full average"}
    results = {x["control"]:x for x in rows("dev_cascade_contrasts.csv")}
    fig, ax = plt.subplots(figsize=(5.1,2.65))
    fig.subplots_adjust(left=.25,right=.977,top=.96,bottom=.23)
    ax.axvline(0,color="#455866",ls="--",lw=1)
    for i,key in enumerate(labels):
        r=results[key]
        avg,lo,hi = [float(r[j])*100 for j in ["delta","lo","hi"]]
        ax.plot([lo,hi],[i,i],lw=1.6,color=teal,solid_capstyle="round")
        ax.plot(avg,i,"o",ms=5,color=ink)
    ax.set_ylim(len(labels)-.55,-.45)
    ax.set_yticks(range(len(labels)),list(labels.values()))
    ax.set_xticks(np.arange(-1,1.6,.5))
    ax.set_xlim(-1.1,1.7)
    ax.set_xlabel("Macro-F1 difference (percentage points)",fontsize=8.4)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.grid(axis="x",color="#d7dfe1",lw=.5)
    ax.set_axisbelow(True)
    fig.savefig(out/"Fig3.pdf",bbox_inches="tight",pad_inches=.04)
    plt.close(fig)


if __name__ == "__main__":
    dest = HERE/"figures"
    dest.mkdir(exist_ok=True)
    matrix_figure(dest)
    benefits_figure(dest)
