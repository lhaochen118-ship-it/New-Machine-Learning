"""Run queued chunks (benchmark/jobs.py) as Kaggle CPU kernels, then merge their outputs back into the repo.

    python -m benchmark.kaggle_batch units                       # work units: chunk x seed subset
    python -m benchmark.kaggle_batch build OUTDIR USER COMMIT UNIT [UNIT ...]
    KAGGLE_API_TOKEN=... kaggle kernels push -p OUTDIR/<kernel>
    kaggle kernels output USER/<kernel> -p DIR
    python -m benchmark.kaggle_batch merge DIR [DIR ...]         # append ok records to each chunk's result file

A kernel fetches this repository at a fixed commit (public, so no credentials), extracts the data with
scripts/setup_data.sh (tabular_data/ from main only when the unit needs it), pins the library versions that the
stored results were produced with, then runs `python -m benchmark.run` for its unit with the chunk's algorithms,
datasets, environment and skip-done files. A canary (HistGB on electricity and pol, seed 0, already in
reference/dev14.jsonl) is run first so that every kernel's environment can be checked for bit-identical results.
Nothing secret and no account name is stored here.
"""
from __future__ import annotations

import glob
import json
import os
import sys

from . import jobs as J

PINS = ["numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.10.0", "pandas==3.0.5", "joblib==1.6.0",
        "xgboost==3.4.1", "lightgbm==4.7.0", "catboost==1.2.10", "gpboost==1.8.0", "pyarrow", "openpyxl"]
REPO = "https://github.com/lhaochen118-ship-it/New-Machine-Learning.git"
LIMIT_S = 11 * 3600  # Kaggle stops a session at 12 h; stop launching earlier so the output is always saved


def _seed_split(name):
    """How each chunk is split into kernels (by seed), sized for 4 cores and well under 12 h."""
    if name.startswith(("r11-main", "ref-r11-1", "ref-r11-2", "ref-r11-3", "ref-r11-4")):
        return [[0], [1], [2]]
    if name == "ref-mc6":
        return [[0], [1], [2]]
    if name == "r10-rs100":
        return [[0, 1, 2], [3, 4]]
    if name.startswith("r11-rs100"):
        return [[0], [1], [2]]
    return None  # whole chunk in one kernel


def units():
    U = {}
    for name, purpose, env, algos, ds, seeds, out, skip in J._chunks():
        if name in ("ref-r11-catboost", "ref-dev14"):
            continue  # already done (CatBoost elsewhere; ref-dev14 locally)
        for i, ss in enumerate(_seed_split(name) or [seeds]):
            ss = [s for s in ss if s in seeds]
            k = name if _seed_split(name) is None else f"{name}-s{''.join(map(str, ss))}"
            U[k] = dict(chunk=name, env=env, algos=algos, datasets=ds, seeds=ss, out=out, skip=skip, limit=LIMIT_S)
    for name, (purpose, cmd, out, tot) in J.SPECIAL.items():
        meta = J.SPECIAL_META[name]
        for ss in _seed_split(name) or [meta["seeds"]]:
            k = f"{name}-s{''.join(map(str, ss))}"
            U[k] = dict(chunk=name, special=True, datasets=meta["datasets"], seeds=ss, out=out, env=meta["env"],
                        limit=LIMIT_S)
    U["smoke"] = dict(chunk="smoke", env={"BENCH_CLF_MAIN": "roc_auc"}, algos=["Dummy", "HistGB"],
                      datasets=["electricity", J.R11[0]], seeds=[0], out=os.path.join(J.RES, "kaggle_smoke.jsonl"),
                      skip=[], limit=1800)  # checks a kernel end to end; never merged
    U["r10-gpboost"]["limit"] = 4 * 3600  # docs/round10_plan.md: direction 0c capped at 4 hours
    return U


def _rel(p):
    return os.path.relpath(p, J.ROOT)


def _cmd(u, out):
    if u.get("special"):
        return ["python", "experiments/round10_catboost_rs.py", "--datasets", ",".join(u["datasets"]), "--seeds",
                ",".join(map(str, u["seeds"])), "--jobs", "4", "--out", out]
    c = ["python", "-m", "benchmark.run", "--algos", ",".join(u["algos"]), "--datasets", ",".join(u["datasets"]),
         "--seeds", ",".join(map(str, u["seeds"])), "--jobs", "4", "--out", out]
    if u["skip"]:
        c += ["--skip-done-in", ",".join(_rel(s) for s in u["skip"])]
    return c


RUNNER = r'''
import json, os, subprocess, sys, time
W = "/kaggle/working"; OUT = W + "/out"; os.makedirs(OUT, exist_ok=True)
LOG = open(W + "/progress.log", "a")
def log(m):
    LOG.write(time.strftime("%H:%M:%S ") + m + "\n"); LOG.flush(); print(m, flush=True)
def sh(c, **kw):
    log("+ " + c); r = subprocess.run(c, shell=True, **kw); log(f"exit {r.returncode}"); return r.returncode
T0 = time.time()
sh(f"{sys.executable} -m pip install -q " + " ".join(PINS))
R = "/kaggle/temp/nml"
sh(f"git init -q {R} && cd {R} && git remote add origin {REPO} && git fetch -q --depth 1 origin {COMMIT} && git checkout -q FETCH_HEAD")
if NEED_MAIN:
    sh(f"git clone -q --depth 1 --branch main {REPO} /kaggle/temp/nml-main")
PY = sys.executable
CMD = [PY if c == "python" else c for c in CMD]
sh(f"cd {R} && mkdir -p data/grinsztajn && (cd datasets/grinsztajn_num && sha256sum -c --quiet SHA256SUMS) && "
   "cat datasets/grinsztajn_num/clf_num.zip.part* > data/clf_num.zip && unzip -oq data/clf_num.zip -d data/grinsztajn && "
   "rm data/clf_num.zip && unzip -oq datasets/grinsztajn_num/reg_num.zip -d data/grinsztajn")
sh(f"cd {R} && BENCH_DATA={R}/data/grinsztajn {PY} -c 'from benchmark import protocol as P; P.verify_data(list(P.ALL)); print(\"data OK\")' > {OUT}/setup.log 2>&1")
base = {k: v for k, v in os.environ.items() if not k.startswith("BENCH_")}
base.update(BENCH_DATA=R + "/data/grinsztajn", PYTHONUNBUFFERED="1")
if NEED_MAIN:
    base["BEYOND_DATA"] = "/kaggle/temp/nml-main/tabular_data"
sh(f"cd {R} && {PY} -m benchmark.run --algos HistGB --datasets electricity,pol --seeds 0 --jobs 2 --out {OUT}/canary.jsonl > {OUT}/canary.stdout 2>&1", env=base)
env = dict(base, **ENV)
left = LIMIT - (time.time() - T0)
log(f"main command, {left/3600:.2f} h left")
with open(OUT + "/run.stdout", "w") as fo:
    try:
        r = subprocess.run(CMD, cwd=R, env=env, stdout=fo, stderr=subprocess.STDOUT, timeout=max(60, left))
        log(f"run exit {r.returncode}")
    except subprocess.TimeoutExpired:
        log("run stopped: time limit (finished jobs are kept)")
n = sum(1 for l in open(OUTFILE) if '"status": "ok"' in l) if os.path.exists(OUTFILE) else 0
log(f"ALL DONE ok={n} after {(time.time()-T0)/3600:.2f} h")
'''


def build(outdir, user, commit, names):
    U = units()
    for name in names:
        u = U[name]
        kname = f"nml-{name}"
        d = os.path.join(outdir, kname)
        os.makedirs(d, exist_ok=True)
        outfile = f"/kaggle/working/out/{os.path.basename(u['out']).replace('.jsonl', '')}__{name}.jsonl"
        need_main = any(x.startswith(("ba:", "gc:")) for x in u["datasets"])
        code = (f"PINS = {PINS!r}\nREPO = {REPO!r}\nCOMMIT = {commit!r}\nNEED_MAIN = {need_main!r}\n"
                f"ENV = {u['env']!r}\nCMD = {_cmd(u, outfile)!r}\nOUTFILE = {outfile!r}\nLIMIT = {u['limit']}\n"
                + RUNNER)
        fn = kname.replace("-", "_") + ".py"
        open(os.path.join(d, fn), "w").write(code)
        meta = dict(id=f"{user}/{kname}", title=kname, code_file=fn, language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=[],
                    kernel_sources=[], competition_sources=[], model_sources=[])
        json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
        print(kname)


def merge(dirs):
    """Append every ok record found in kernel outputs to its chunk's result file, skipping (dataset, algo, seed)
    already ok there. Error records are not copied (the job is simply re-run)."""
    U = units()
    for d in dirs:
        for f in glob.glob(os.path.join(d, "**", "*__*.jsonl"), recursive=True):
            unit = os.path.basename(f).split("__", 1)[1][:-len(".jsonl")]
            out = U[unit]["out"]
            have = J._done([out]) if os.path.exists(out) else set()
            if U[unit].get("special"):  # round10_catboost_rs records: (dataset, seed)
                have = {(r["dataset"], r["seed"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
            add = []
            for line in open(f):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("status", "ok") != "ok":
                    continue
                key = (r["dataset"], r["seed"]) if U[unit].get("special") else \
                    (r["dataset"], r.get("algorithm_spec", r["algorithm"]), r["seed"])
                if key in have:
                    continue
                have.add(key)
                add.append(json.dumps(r) + "\n")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "a") as fo:
                fo.writelines(add)
            print(f"{unit}: +{len(add)} -> {_rel(out)}")


def main(argv):
    if argv[0] == "units":
        for k, u in units().items():
            print(k, u["chunk"], u["seeds"])
    elif argv[0] == "build":
        build(argv[1], argv[2], argv[3], argv[4:])
    elif argv[0] == "merge":
        merge(argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
