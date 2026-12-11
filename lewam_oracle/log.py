"""Per-decision log of a run: one row per replanning decision, per-candidate arrays of shape (decisions, N).

Fields: episode (draw index), decision (index within the episode), steps_to_goal (planner countdown, in chunks),
chosen (executed candidate), episode_success (closed-loop outcome), cost_pred (planner's latent cost after refinement),
cost_real (latent cost of the real frame at the end of the plan), reach (candidate reaches the goal in simulation),
dist_true (true task distance at the end of the plan). `meta` holds run settings as "key=value" strings."""

from __future__ import annotations

from pathlib import Path

import numpy as np

PER_CAND = ("cost_pred", "cost_real", "reach", "dist_true")
PER_DEC = ("episode", "decision", "steps_to_goal", "chosen", "episode_success")


class RunLog:
    def __init__(self, meta: dict):
        self.meta, self.rows = meta, []

    def add(self, **row) -> None:
        n = len(row["cost_pred"])
        assert all(np.asarray(row[k]).shape == (n,) for k in PER_CAND)
        row.setdefault("episode_success", -1)
        self.rows.append(row)

    def set_episode_outcome(self, episode: int, success: bool) -> None:
        for r in self.rows:
            if r["episode"] == episode:
                r["episode_success"] = int(success)

    def save(self, path) -> None:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        out = {k: np.stack([np.asarray(r[k], np.float32) for r in self.rows]) for k in PER_CAND}
        out["reach"] = out["reach"].astype(np.int8)
        out.update({k: np.asarray([r[k] for r in self.rows], np.int32) for k in PER_DEC})
        np.savez_compressed(path, meta=np.array([f"{k}={v}" for k, v in sorted(self.meta.items())]), **out)


def load(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = dict(str(m).split("=", 1) for m in d["meta"])
    return d
