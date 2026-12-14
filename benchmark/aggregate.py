"""Turn the per-seed JSON lines into per-(dataset, algorithm) summaries and rankings."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd

from . import protocol as P


def read_runs(path) -> pd.DataFrame:
    """Per-seed records from a .jsonl file or from the Raw_Runs sheet of a benchmark workbook. When a job
    appears more than once (a resumed run), the last successful record wins."""
    if str(path).endswith(".xlsx"):
        df = pd.read_excel(path, sheet_name="Raw_Runs")
        if "best_cfg" in df:
            df["best_cfg"] = df["best_cfg"].map(lambda s: json.loads(s) if isinstance(s, str) else s)
        return df
    rows = [json.loads(line) for line in open(path) if line.strip()]
    df = pd.DataFrame(rows)
    df["_ok"] = (df["status"] == "ok").astype(int)
    df = df.sort_values("_ok").drop_duplicates(["dataset", "algorithm", "seed"], keep="last").drop(columns="_ok")
    return df.sort_values(["dataset", "algorithm", "seed"]).reset_index(drop=True)


def _cfg_key(c):
    return json.dumps(c, sort_keys=True)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, algorithm): mean and std (ddof=1) over seeds for every metric, timings,
    selected configurations, status and errors."""
    out = []
    for (ds, al), g in runs.groupby(["dataset", "algorithm"], sort=False):
        task = P.DATASETS[ds][0]
        ok = g[g["status"] == "ok"]
        r = {"dataset": ds, "task": task, "algorithm": al, "n_seeds_ok": len(ok), "n_seeds_error": len(g) - len(ok),
             "seeds": ",".join(str(int(s)) for s in sorted(g["seed"]))}
        for m in P.METRICS[task]:
            col = f"test_{m}"
            v = ok[col].astype(float) if col in ok else pd.Series(dtype=float)
            r[f"{m}_mean"] = float(v.mean()) if v.notna().any() else np.nan
            r[f"{m}_std"] = float(v.std(ddof=1)) if v.notna().sum() > 1 else np.nan
        for t in ("train_time_s", "predict_time_s", "tuning_time_s"):
            r[t] = float(ok[t].mean()) if len(ok) else np.nan
        cfgs = [_cfg_key(c) for c in ok["best_cfg"]] if len(ok) else []
        if cfgs:
            top, cnt = Counter(cfgs).most_common(1)[0]
            r["config_most_selected"] = f"{top}  ({cnt}/{len(cfgs)} seeds)"
            r["config_by_seed"] = "; ".join(f"seed {int(s)}: {_cfg_key(c)}" for s, c in zip(ok["seed"], ok["best_cfg"]))
        else:
            r["config_most_selected"] = r["config_by_seed"] = ""
        r["status"] = "OK" if len(ok) == len(g) else ("FAILED" if len(ok) == 0 else "PARTIAL")
        errs = g.loc[g["status"] != "ok", "error"] if "error" in g else []
        r["errors"] = " | ".join(sorted(set(map(str, errs))))[:1000]
        out.append(r)
    S = pd.DataFrame(out)
    S["rank"] = np.nan
    for ds, g in S.groupby("dataset"):
        key = f"{P.MAIN[P.DATASETS[ds][0]]}_mean"
        asc = not P.HIGHER_IS_BETTER[P.MAIN[P.DATASETS[ds][0]]]
        S.loc[g.index, "rank"] = g[key].rank(ascending=asc, method="min")
    return S


def best_two(S: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds in P.DATASETS:
        g = S[S["dataset"] == ds]
        if g.empty:
            continue
        m = P.MAIN[P.DATASETS[ds][0]]
        g = g.sort_values(f"{m}_mean", ascending=not P.HIGHER_IS_BETTER[m])
        rows.append({"Dataset": ds, "Task": "Classification" if P.DATASETS[ds][0] == "clf" else "Regression",
                     "Best Algorithm": g.iloc[0]["algorithm"], "Best Score": g.iloc[0][f"{m}_mean"],
                     "Best Std": g.iloc[0][f"{m}_std"],
                     "Second Best": g.iloc[1]["algorithm"] if len(g) > 1 else "",
                     "Second Score": g.iloc[1][f"{m}_mean"] if len(g) > 1 else np.nan,
                     "Gap (best - second)": g.iloc[0][f"{m}_mean"] - g.iloc[1][f"{m}_mean"] if len(g) > 1 else np.nan,
                     "Metric": P.METRIC_LABEL[m] + (" (↑)" if P.HIGHER_IS_BETTER[m] else " (↓)")})
    return pd.DataFrame(rows)


def leaderboard(S: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = S["dataset"].nunique()
    for al, g in S.groupby("algorithm"):
        rows.append({"Algorithm": al, "Mean rank": g["rank"].mean(), "Wins (rank 1)": int((g["rank"] == 1).sum()),
                     "Top 3": int((g["rank"] <= 3).sum()), "Datasets": len(g),
                     "Mean accuracy (7 clf)": g.loc[g.task == "clf", "accuracy_mean"].mean(),
                     "Mean R² (7 reg)": g.loc[g.task == "reg", "r2_mean"].mean(),
                     "Median train time (s)": g["train_time_s"].median(),
                     "Median predict time (s)": g["predict_time_s"].median(),
                     "Seeds failed": int(g["n_seeds_error"].sum())})
    L = pd.DataFrame(rows).sort_values(["Mean rank", "Wins (rank 1)"], ascending=[True, False]).reset_index(drop=True)
    L.insert(0, "Overall rank", range(1, len(L) + 1))
    assert all(L["Datasets"] == n)
    return L
