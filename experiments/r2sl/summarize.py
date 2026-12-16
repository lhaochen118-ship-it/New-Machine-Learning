"""Write run_manifest.json and wave_summary.md for an R2SL wave from its result rows.

    python -m experiments.r2sl.summarize --wave 0
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from r2sl import CONFIG, VERSION, config_hash  # noqa: E402

CORE_U = ["U01", "U02", "U03", "U04", "U05", "U06", "U07", "U08", "U09", "U10", "U15", "U16"]
INTEGRITY_S = ["S01", "S09", "S12"]
MECH = ["S02", "S03", "S04", "S05"]


def _versions():
    out = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "sklearn", "catboost", "pandas"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def latest(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        rows[r["test_id"]] = r                       # later rows of the same ID supersede earlier ones in the
    return rows                                      # summary; every row stays in the immutable jsonl


def manifest(wave, extra=None):
    sha = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    spec = os.path.join(ROOT, "docs", "r2sl", "spec_v1.0")
    spec_hash = {f: hashlib.sha256(open(os.path.join(spec, f), "rb").read()).hexdigest()
                 for f in sorted(os.listdir(spec)) if os.path.isfile(os.path.join(spec, f))}
    return dict(r2sl_version=VERSION, wave=wave, git_sha=sha, config=CONFIG, config_hash=config_hash(),
                spec_files_sha256=spec_hash, hardware=dict(cpus=os.cpu_count(), machine=platform.machine(),
                                                           system=platform.system()),
                packages=_versions(), threads=dict(OMP_NUM_THREADS=1), source_anchor="graft@6a7805b",
                constraints=["CPU only", "Wave 3 not run (needs >=50 external datasets and approval)",
                             "extensions HG/SG/ORL/CROP not implemented; their simulation tests SKIPPED"],
                **(extra or {}))


def wave0():
    out = os.path.join(ROOT, "results", "r2sl", "wave0")
    rows = latest(os.path.join(out, "test_results.jsonl"))
    st = lambda t: rows.get(t, {}).get("status", "MISSING")
    obs = lambda t: rows.get(t, {}).get("observed", {}) or {}
    core_ok = all(st(t) == "PASS" for t in CORE_U)
    integ_ok = all(st(t) == "PASS" for t in INTEGRITY_S)
    mech_rows = {t: (obs(t).get("median_ratio"), obs(t).get("median_gain_E")) for t in MECH}
    mech_ok = all(r is not None and r >= 0.8 and g is not None and g > 0 for r, g in mech_rows.values())
    s01_ok = st("S01") == "PASS"
    s09_ok = st("S09") == "PASS"
    l01_ok = st("L01") == "PASS"
    gate = core_ok and integ_ok and mech_ok and s01_ok and s09_ok and l01_ok
    lines = ["# R2SL Wave 0 — tóm tắt cổng", "",
             f"Kết luận cổng cơ chế: **{'ĐẠT' if gate else 'KHÔNG ĐẠT'}**", "",
             "| Test | Nhánh | Trạng thái | Giá trị quan sát chính | Ngưỡng |", "|:--|:--|:--|:--|:--|"]
    for tid, r in rows.items():
        o = r.get("observed") or {}
        key = {k: o[k] for k in list(o)[:4] if not isinstance(o[k], (dict, list))} if o else r.get("reason", "")
        lines.append(f"| {tid} | {r['branch']} | {r['status']} | {json.dumps(key, ensure_ascii=False)[:160]} | "
                     f"{r['threshold'][:90]} |")
    lines += ["", "## Danh sách điều kiện của cổng cơ chế (đặc tả mục 6)", "",
              f"- U lõi (U01–U10, U15, U16) đều PASS: {core_ok}",
              f"- S01, S09, S12 (toàn vẹn) đều PASS: {integ_ok}",
              *[f"- {t}: trung vị tỉ lệ oracle {r if r is None else round(r, 3)} (≥ 0,8), trung vị lợi ích E "
                f"{g if g is None else round(g, 4)} (> 0)" for t, (r, g) in mech_rows.items()],
              f"- S01 tỉ lệ chấp nhận sai không lớn hơn 0,05 một cách có ý nghĩa: {s01_ok}",
              f"- S09 điểm lặp tốt hơn NS: {s09_ok}",
              f"- L01 ≤ 2 GiB, không có ma trận n×n ở n = 100 000: {l01_ok}"]
    open(os.path.join(out, "wave_summary.md"), "w").write("\n".join(lines) + "\n")
    m = manifest(0, dict(tests=len(rows), statuses={t: r["status"] for t, r in rows.items()}, gate_pass=gate))
    json.dump(m, open(os.path.join(out, "run_manifest.json"), "w"), indent=1)
    print("\n".join(lines))
    return gate


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", type=int, default=0)
    a = ap.parse_args()
    if a.wave == 0:
        wave0()
