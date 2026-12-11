"""Figures of the README from results/logs (matplotlib).  python scripts/make_figures.py -> results/figures/*.png"""
from math import comb
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze import first_decision, episode_success, runs  # noqa: E402

OUT = ROOT / "results/figures"; OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#999999"      # Okabe-Ito
GROUPS = [("Puzzle\nheld-out", "puzzle_heldout_h100_s{s}", (42,)), ("Puzzle", "puzzle_h100_s{s}", (42, 0, 1)),
          ("Push-T", "pusht_h100_s{s}", (42,)), ("Scene", "scene_h100_s{s}", (42,))]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def fig_selection():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    x = np.arange(len(GROUPS)); w = 0.38
    rows = []
    for name, pre, seeds in GROUPS:
        L, P = runs(pre + "_learned", seeds), runs(pre + "_privileged", seeds)
        pres = sel = n = 0; rnd = 0.0
        for _, d in L:
            p, k = first_decision(d); pres += p.sum(); sel += (p & k).sum(); n += len(p)
            rnd += d["reach"][d["decision"] == 0].mean(1).sum()
        sl = sum(sum(episode_success(d).values()) for _, d in L); sp = sum(sum(episode_success(d).values()) for _, d in P)
        rows.append((pres, sel, sl, sp, n, rnd))
    for ax, (i, j), (la, lb), title in (
            (axes[0], (0, 1), ("reaching candidate in the pool", "latent MSE selects it"), "First decision of each episode"),
            (axes[1], (2, 3), ("select by latent MSE (LeWAM)", "privileged selection"), "Episode success")):
        for off, idx, col, lab, hatch in ((-w / 2, i, GREY if i == 0 else BLUE, la, ""), (w / 2, j, ORANGE if j == 3 else BLUE, lb, "//" if j == 1 else "")):
            v = np.array([r[idx] / r[4] for r in rows])
            bars = ax.bar(x + off, v, w, color=col, hatch=hatch, edgecolor="white", label=lab)
            for b, r in zip(bars, rows):
                top = max(b.get_height(), r[5] / r[4] if idx == 1 else 0)
                ax.text(b.get_x() + b.get_width() / 2, top + 0.025, f"{r[idx]}/{r[4]}", ha="center", fontsize=7)
        if i == 0:      # expected reaching picks under a uniform random choice from the same pool
            ax.scatter(x + w / 2, [r[5] / r[4] for r in rows], marker="_", s=260, color="black", linewidths=1.6, zorder=3,
                       label="random choice from the same pool (expected)")
        ax.set(xticks=x, xticklabels=[g[0] for g in GROUPS], ylim=(0, 1.12), ylabel="fraction of episodes", title=title)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(OUT / "selection_gap.png", dpi=200)


def rank_cdf(arms, N=32):
    """Rank (0 = lowest latent MSE) of the best-ranked reaching candidate, over decisions with >= 1 reaching
    candidate, and the same under random selection given each decision's number of reaching candidates."""
    ranks, chance = [], np.zeros(N)
    for _, d in arms:
        for i in np.where(d["reach"].any(1))[0]:
            y, c = d["reach"][i].astype(bool), d["cost_pred"][i]
            order = np.argsort(c, kind="stable"); ranks.append(int(np.where(y[order])[0][0]))
            k = int(y.sum()); chance += [1 - comb(N - r - 1, k) / comb(N, k) for r in range(N)]
    r = np.array(ranks)
    return np.array([(r <= t).mean() for t in range(N)]), chance / len(r), len(r)


def fig_rank():
    sets = [("Puzzle held-out", "puzzle_heldout_h100_s{s}_learned", (42,)), ("Push-T", "pusht_h100_s{s}_learned", (42,)),
            ("Scene", "scene_h100_s{s}_learned", (42,))]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), layout="constrained", sharey=True)
    for ax, (name, pre, seeds) in zip(axes, sets):
        obs, ch, n = rank_cdf(runs(pre, seeds))
        t = np.arange(1, 33)
        ax.step(t, obs, where="post", color=BLUE, lw=1.8, label="latent MSE")
        ax.step(t, ch, where="post", color=GREY, lw=1.4, ls="--", label="random choice")
        ax.set(title=f"{name} (n = {n} decisions)", xlabel="rank of best reaching candidate", xlim=(1, 32), ylim=(0, 1.02))
        ax.set_xticks([1, 8, 16, 24, 32])
    axes[0].set_ylabel("fraction of decisions\n(rank <= x)")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.savefig(OUT / "rank_of_reaching_candidate.png", dpi=200)


if __name__ == "__main__":
    fig_selection(); fig_rank(); print("written", sorted(p.name for p in OUT.iterdir()))
