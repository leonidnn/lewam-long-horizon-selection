"""All tables of the README from the per-decision logs in results/logs (numpy only, a few seconds on a CPU).

  python scripts/analyze.py            -> results/tables.md and results/tables.json
Unit = episode. "First decision" = the first planning step of each episode, where every arm starts from the same state
with the same candidate pool. A candidate "reaches" the goal if the task's success predicate fires at any step when it is
executed open loop from that state (until the goal time). Confidence intervals: 95% percentile bootstrap over episodes,
resampled within each seed, 4000 resamples, seed 0. Paired arm comparisons: exact McNemar test on discordant episodes.
"""
from __future__ import annotations

import json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lewam_oracle.log import load

LOGS = ROOT / "results/logs"
B, FS, EXEC = 4000, 5, 25
END_EPS = 0.5 * np.tanh(0.04)      # Puzzle: dist_true below this <=> all buttons right and end effector within 0.04


def runs(prefix, seeds=(42, 0, 1)):
    out = []
    for s in seeds:
        f = LOGS / f"{prefix.format(s=s)}.npz"
        if f.exists():
            out.append((s, load(f)))
    return out


# ---------- per-episode helpers ----------
def episode_success(d):
    return {int(k): int(d["episode_success"][d["episode"] == k][0]) for k in np.unique(d["episode"])}


def first_decision(d, label="first_hit"):
    """Per episode at decision 0: (pool contains a reaching candidate, executed candidate reaches)."""
    m = d["decision"] == 0
    y = d["reach"][m].astype(bool) if label == "first_hit" else d["dist_true"][m] < END_EPS
    ch = d["chosen"][m]
    return y.any(1), y[np.arange(len(ch)), ch]


def boot(groups, stat, seed=0):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B):
        v = stat([g[i] for g in groups if len(g) for i in rng.integers(0, len(g), len(g))])
        if np.isfinite(v):
            vals.append(v)
    return [float(x) for x in np.percentile(vals, [2.5, 97.5])] if vals else [math.nan, math.nan]


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else float(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n))


# ---------- tables ----------
def first_decision_table(arms, label="first_hit"):
    """present: pools with a reaching candidate; picked: the executed candidate reaches; random: expected number of
    reaching picks if the candidate were chosen uniformly at random from the same pool (sum of #reaching / N)."""
    present = picked = n = 0; rnd = 0.0
    for _, d in arms:
        p, k = first_decision(d, label); present += int(p.sum()); picked += int((p & k).sum()); n += len(p)
        m = d["decision"] == 0
        y = d["reach"][m].astype(bool) if label == "first_hit" else d["dist_true"][m] < END_EPS
        rnd += float(y.mean(1).sum())
    return dict(episodes=n, present=present, picked=picked, random=rnd)


def mean_reaching(arms):
    """Mean number of reaching candidates at the first decision, over pools that contain at least one."""
    v = [int(r.sum()) for _, d in arms for r in d["reach"][d["decision"] == 0] if r.any()]
    return float(np.mean(v))


def paired(learned, privileged):
    """Closed-loop success of the two selectors on the same episodes (same seed, same draw index)."""
    pairs, groups = [], []
    for (s1, a), (s2, b) in zip(learned, privileged):
        assert s1 == s2
        ea, eb = episode_success(a), episode_success(b)
        common = sorted(set(ea) & set(eb))
        pairs += [(ea[k], eb[k]) for k in common]
        groups.append([eb[k] - ea[k] for k in common])
    p = np.array(pairs)
    b, c = int(((p[:, 1] == 1) & (p[:, 0] == 0)).sum()), int(((p[:, 1] == 0) & (p[:, 0] == 1)).sum())
    return dict(episodes=len(p), learned=int(p[:, 0].sum()), privileged=int(p[:, 1].sum()), privileged_only=b,
                learned_only=c, mcnemar_p=mcnemar(b, c), diff=float((p[:, 1] - p[:, 0]).mean()),
                diff_ci=boot(groups, lambda v: float(np.mean(v))))


def score_step(stg, H):
    """Env step at which the planner takes its predicted cost (goal time, clamped to the plan; lewam planners.py)."""
    R = max(1, round(H / FS)); return int(min(max(round(stg), 1), R)) * FS


def label_step(stg, H):
    """Env steps executed when a candidate is labelled (cost_real and dist_true are taken after the last one)."""
    R = max(1, round(H / FS)); g = int(min(max(round(stg), 1), R))
    return max(int(min(max(1, min(R, max(g, (EXEC + FS - 1) // FS))) * FS, g * FS)), EXEC)


def real_vs_pred(arms, H):
    """Decisions where the planner's score step equals the labelling step (real-frame and predicted cost refer to the
    same time): how often the argmin of each cost reaches the goal."""
    n = cov = hr = hp = 0; rnd = 0.0
    for _, d in arms:
        for i in range(len(d["episode"])):
            if score_step(d["steps_to_goal"][i], H) != label_step(d["steps_to_goal"][i], H):
                continue
            y = d["reach"][i]; n += 1; cov += int(y.any()); rnd += float(y.mean())
            hr += int(y[np.nanargmin(d["cost_real"][i])]); hp += int(y[np.argmin(d["cost_pred"][i])])
    return dict(decisions=n, with_reaching=cov, argmin_real_reaches=hr, argmin_pred_reaches=hp, random=rnd)


def spearman(a, b):
    ra, rb = (np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float) for x in (a, b))
    for r, x in ((ra, a), (rb, b)):                      # average ranks for ties
        for v in np.unique(x):
            m = x == v
            if m.sum() > 1:
                r[m] = r[m].mean()
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else math.nan


def what_cost_tracks(arms):
    """Puzzle: within a decision, rank correlation of the real-frame latent cost with (a) the end-effector error and
    (b) the number of mismatched buttons at the end of the plan (dist_true = buttons + 0.5 tanh(eef error)).
    Decisions where the button count varies among candidates; mean over decisions, CI over episodes within seed."""
    ge, gb, n = [], [], 0
    for _, d in arms:
        per_e, per_b = {}, {}
        for i in range(len(d["episode"])):
            dt, c = d["dist_true"][i].astype(float), d["cost_real"][i].astype(float)
            btn = np.floor(dt); eef = dt - btn
            if np.unique(btn).size < 2:
                continue
            n += 1; k = int(d["episode"][i])
            per_e.setdefault(k, []).append(spearman(c, eef)); per_b.setdefault(k, []).append(spearman(c, btn))
        ge.append(list(per_e.values())); gb.append(list(per_b.values()))
    mean = lambda eps: float(np.nanmean(np.concatenate(eps))) if eps else math.nan
    allv = lambda g: [e for s in g for e in s]
    return dict(decisions=n, rho_eef=mean(allv(ge)), rho_eef_ci=boot(ge, mean),
                rho_buttons=mean(allv(gb)), rho_buttons_ci=boot(gb, mean))


def main():
    J = {}
    J["heldout_first_decision"] = first_decision_table(runs("puzzle_heldout_h100_s{s}_learned", (42,)))
    J["heldout_first_decision_end_of_plan"] = first_decision_table(runs("puzzle_heldout_h100_s{s}_learned", (42,)), "end")
    J["heldout_closed_loop"] = paired(runs("puzzle_heldout_h100_s{s}_learned", (42,)), runs("puzzle_heldout_h100_s{s}_privileged", (42,)))
    (_, dl), = runs("puzzle_heldout_h100_s{s}_learned", (42,)); (_, dp), = runs("puzzle_heldout_h100_s{s}_privileged", (42,))
    pres = dict(zip(dl["episode"][dl["decision"] == 0].astype(int), first_decision(dl)[0]))
    succ = episode_success(dp)
    J["heldout_privileged_success_without_reaching_first_pool"] = dict(
        successes=int(sum(succ.values())), from_pools_without_reaching=int(sum(v for k, v in succ.items() if not pres[k])))
    J["tasks"] = {}
    for task, seeds in (("puzzle", (42, 0, 1)), ("pusht", (42,)), ("scene", (42,))):
        L, P = runs(task + "_h100_s{s}_learned", seeds), runs(task + "_h100_s{s}_privileged", seeds)
        J["tasks"][task] = dict(first_decision=first_decision_table(L), closed_loop=paired(L, P))
    J["puzzle_horizon"] = {H: dict(first_decision=first_decision_table(runs(f"puzzle_h{H}_s{{s}}_learned")),
                                   success=sum(sum(episode_success(d).values()) for _, d in runs(f"puzzle_h{H}_s{{s}}_learned")),
                                   episodes=sum(len(episode_success(d)) for _, d in runs(f"puzzle_h{H}_s{{s}}_learned")),
                                   mean_reaching=mean_reaching(runs(f"puzzle_h{H}_s{{s}}_learned")))
                           for H in (25, 50, 100)}
    J["puzzle_n128"] = paired(runs("puzzle_h100_s{s}_n128_learned", (42,)), runs("puzzle_h100_s{s}_n128_privileged", (42,)))
    J["real_vs_pred"] = {H: real_vs_pred(runs(f"puzzle_h{H}_s{{s}}_learned"), H) for H in (50, 100)}
    J["what_cost_tracks"] = {H: what_cost_tracks(runs(f"puzzle_h{H}_s{{s}}_learned")) for H in (25, 50, 100)}
    (ROOT / "results/tables.json").write_text(json.dumps(J, indent=1))

    f2 = lambda x: f"{x:.2f}"; ci = lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]"
    h, he, hc = J["heldout_first_decision"], J["heldout_first_decision_end_of_plan"], J["heldout_closed_loop"]
    T = ["# Tables (generated by scripts/analyze.py from results/logs)", "",
         "## 1. Held-out Puzzle, goal offset 100 (50 new episodes, seed 42, 32 candidates)", "",
         "| | count |", "|---|---|",
         f"| first decision: pool contains a candidate that reaches the goal | {h['present']}/{h['episodes']} |",
         f"| first decision: latent MSE selects such a candidate | {h['picked']}/{h['episodes']} |",
         f"| first decision: expected under a random choice from the same pool | {h['random']:.1f}/{h['episodes']} |",
         f"| episode success, selection by latent MSE (LeWAM) | {hc['learned']}/{hc['episodes']} |",
         f"| episode success, privileged selection | {hc['privileged']}/{hc['episodes']} |", "",
         f"Paired: {hc['privileged_only']} episodes succeed only with privileged selection, {hc['learned_only']} only with latent MSE; "
         f"exact McNemar p = {hc['mcnemar_p']:.1e}; difference {100 * hc['diff']:+.0f} points, 95% CI [{100 * hc['diff_ci'][0]:.0f}, {100 * hc['diff_ci'][1]:.0f}].",
         f"With success counted at the end of the plan instead of first hit: present {he['present']}/{he['episodes']}, selected {he['picked']}/{he['episodes']}.",
         f"Privileged successes whose first pool had no reaching candidate: {J['heldout_privileged_success_without_reaching_first_pool']['from_pools_without_reaching']} of {J['heldout_privileged_success_without_reaching_first_pool']['successes']}.", "",
         "## 2. Three tasks, goal offset 100 (released training-file episodes; Puzzle 3 seeds x 25, Push-T and Scene seed 42 x 25)", "",
         "| task | first decision: reaching candidate present | latent MSE selects it | random choice (expected) | success: latent MSE | success: privileged | discordant (priv. only : MSE only) | McNemar p |",
         "|---|---|---|---|---|---|---|---|"]
    for task, r in J["tasks"].items():
        fd, cl = r["first_decision"], r["closed_loop"]
        T.append(f"| {task} | {fd['present']}/{fd['episodes']} | {fd['picked']}/{fd['episodes']} | {fd['random']:.1f} | {cl['learned']}/{cl['episodes']} | "
                 f"{cl['privileged']}/{cl['episodes']} | {cl['privileged_only']} : {cl['learned_only']} | {cl['mcnemar_p']:.2g} |")
    T += ["", "## 3. Puzzle by goal offset (latent MSE selection, 3 seeds x 25 episodes)", "",
          "| goal offset | first decision: reaching candidate present | latent MSE selects it | random choice (expected) | mean reaching candidates of 32 (pools with at least one) | episode success |", "|---|---|---|---|---|---|"]
    for H, r in J["puzzle_horizon"].items():
        fd = r["first_decision"]
        T.append(f"| {H} | {fd['present']}/{fd['episodes']} | {fd['picked']}/{fd['episodes']} | {fd['random']:.1f} | {r['mean_reaching']:.1f} | {r['success']}/{r['episodes']} |")
    T += ["", "Offset 50 has 74 episodes: the seed-42 run stopped after 24 of 25 episodes."]
    n1 = J["puzzle_n128"]
    T += ["", f"## 4. More candidates (Puzzle, offset 100, seed 42, 128 candidates): success latent MSE {n1['learned']}/{n1['episodes']}, "
          f"privileged {n1['privileged']}/{n1['episodes']} (32 candidates: see table 2).", "",
          "## 5. Latent MSE on predicted vs real frames (Puzzle, 3 seeds; decisions where both refer to the same time step)", "",
          "| goal offset | decisions | with a reaching candidate | argmin of latent MSE on real frame reaches | argmin of predicted latent MSE reaches | random choice (expected) |",
          "|---|---|---|---|---|---|"]
    for H, r in J["real_vs_pred"].items():
        T.append(f"| {H} | {r['decisions']} | {r['with_reaching']} | {r['argmin_real_reaches']} | {r['argmin_pred_reaches']} | {r['random']:.1f} |")
    T += ["", "## 6. What the latent MSE tracks (Puzzle, real frames, 3 seeds): mean within-decision Spearman correlation", "",
          "| goal offset | decisions | with end-effector error | with number of mismatched buttons |", "|---|---|---|---|"]
    for H, r in J["what_cost_tracks"].items():
        T.append(f"| {H} | {r['decisions']} | {f2(r['rho_eef'])} {ci(r['rho_eef_ci'])} | {f2(r['rho_buttons'])} {ci(r['rho_buttons_ci'])} |")
    (ROOT / "results/tables.md").write_text("\n".join(T) + "\n")
    print("\n".join(T))


if __name__ == "__main__":
    main()
