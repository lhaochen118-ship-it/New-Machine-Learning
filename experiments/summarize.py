"""Turn results/*.csv into the markdown tables used in REPORT.md / README.md."""
import os
import pandas as pd

R = os.path.join(os.path.dirname(__file__), "..", "results")
LOWER = {"rmse", "mae", "logloss", "fit_s", "predict_s"}


def table(df, metric, methods):
    g = df.groupby(["dataset", "method"])[metric].agg(["mean", "std"])
    lines = ["| dataset | " + " | ".join(methods) + " |", "|---" * (len(methods) + 1) + "|"]
    for ds in df.dataset.unique():
        means = {m: g.loc[(ds, m), "mean"] for m in methods if (ds, m) in g.index}
        if not means:
            continue
        best = (min if metric in LOWER else max)(means.values())
        cells = []
        for m in methods:
            if (ds, m) not in g.index:
                cells.append("–"); continue
            mu, sd = g.loc[(ds, m)]
            fmt = "{:.2f}" if metric in ("rmse", "mae") and mu > 10 else "{:.3f}"
            s = (fmt + " ± " + fmt).format(mu, sd)
            cells.append(f"**{s}**" if mu == best else s)
        lines.append(f"| {ds} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    out = []
    frames = [pd.read_csv(os.path.join(R, f)) for f in ("main.csv", "digits.csv", "digits_baselines.csv") if os.path.exists(os.path.join(R, f))]
    if frames:
        df = pd.concat(frames)
        meth = ["CSAK", "GP-RBF", "SVM", "XGBoost", "LightGBM", "RandomForest"]
        for task, mets in (("clf", ["accuracy", "auc", "logloss"]), ("reg", ["rmse", "r2"])):
            for m in mets + ["fit_s"]:
                out += [f"### main / {task} / {m} (mean ± sd over 5 seeds)", table(df[df.task == task], m, meth), ""]
    p = os.path.join(R, "ablation.csv")
    if os.path.exists(p) and frames:
        extra = [pd.read_csv(os.path.join(R, "auto.csv"))] if os.path.exists(os.path.join(R, "auto.csv")) else []
        ab = pd.concat([pd.read_csv(p), *extra, df[df.method.isin(["CSAK", "GP-RBF"]) & df.dataset.isin(pd.read_csv(p).dataset.unique())]])
        meth = ["CSAK", "CSAK-no-copula", "CSAK-stump-only", "CSAK-smooth-only", "CSAK-order2",
                "CSAK-additive", "CSAK-auto", "CSAK-split-density", "GP-RBF-copula", "GP-RBF"]
        for task, m in (("clf", "accuracy"), ("clf", "logloss"), ("reg", "rmse")):
            out += [f"### ablation / {task} / {m}", table(ab[ab.task == task], m, meth), ""]
    p = os.path.join(R, "robust.csv")
    if os.path.exists(p) and frames:
        rb = pd.read_csv(p)
        clean = df[df.dataset.isin(rb.dataset.unique()) & df.method.isin(rb.method.unique())].copy()
        clean["corruption"] = "clean"
        rb = pd.concat([clean, rb])
        meth = ["CSAK", "GP-RBF", "SVM", "XGBoost", "LightGBM", "RandomForest"]
        for c in ("clean", "monotone", "outliers"):
            out += [f"### robustness / rmse / {c}", table(rb[rb.corruption == c], "rmse", meth), ""]
    open(os.path.join(R, "summary.md"), "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
