"""只使用本目录的脱敏文件，复核清单、主要表格间的关系与引用数字。"""
from pathlib import Path
import csv
import hashlib
import math

base = Path(__file__).resolve().parent


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(x, y, tol=1e-6):
    check(math.isclose(float(x), float(y), abs_tol=tol, rel_tol=0), (x, y))


def rows(name, n):
    with (base / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    check(len(data) == n, (name, len(data), n))
    return data


def index(data, fields):
    keys = {tuple(r[k] for k in fields.split()): r for r in data}
    check(len(data) == len(keys), "Duplicate " + fields)
    return keys


for manifest in ["plan", "post", "scope", "ridge", "files"]:
    lines = (base / (manifest + ".sha256")).read_text().splitlines()
    check(len(lines) > 0, manifest)
    for line in lines:
        digest, name = line.split(maxsplit=1)
        file = base / Path(name).name
        check(hashlib.sha256(file.read_bytes()).hexdigest() == digest, file.name)

mae = index(rows("mae", 448), "mode fold cohort target model")
for r in rows("paired", 576):
    group = tuple(r[k] for k in ("mode", "fold", "cohort", "target"))
    a, b = [mae[group + (r[k],)] for k in ("model", "other")]
    for k in ("n", "segments"):
        check(a[k] == b[k] == r[k], (group, k))
    delta = float(a["temp"]) - float(b["temp"])
    close(delta, r["delta"])
    close(100 * delta / float(b["temp"]), r["pct"], 1e-4)

audit = rows("S6_A_audit", 1)[0]
check([int(audit[k]) for k in ("rows", "dups", "invalid")] == [64155, 0, 6], audit)
counts = index(rows("S6_A_coverage", 16), "mode strict fold")
check(sum(int(v["n_pairs"]) for v in counts.values()) == 64149, "pairs")
period = index(rows("S6_A_by_period", 176), "mode strict fold response")
for key, r in period.items():
    c = counts[key[:3]]
    check(r["n"] == c["n_pairs"] and r["segments"] == c["paired_query_segments"], key)
    close(float(r["mean_abs_far"]) - float(r["mean_abs_near"]), r["mean_contrast"])

review = index(rows("S6_A_review", 24), "mode strict subset")
for key, r in review.items():
    if key[-1] == "all":
        check(sum(int(c["n_pairs"]) for k, c in counts.items() if k[:2] == key[:2])
              == int(r["pairs"]), key)
    close(float(r["mae_far"]) - float(r["mae_near"]), r["improvement"])

pressure = index(rows("S6_pressure", 90), "model phase subset field")
for model, effect in [("original", 0.31072075), ("current", 0.04719628)]:
    r = pressure[(model, "late", "balanced", "press")]
    check((int(r["n"]), int(r["runs"])) == (4510, 52), model)
    close(r["effect"], effect)

coverage = index(rows("S6_coverage_B", 3), "fold")
for c in coverage.values():
    close(int(c["common_covered"]) / int(c["n_eligible"]), c["common_support_rate"])
    check(sum(int(c[k]) for k in ("common_covered", "fixed_only", "rolling_only", "neither"))
          == int(c["n_eligible"]), c["fold"])
verified = index([r for r in rows("S6_B_review", 108) if r["double_check"] == "1"],
                 "fold test method")
check(len(verified) == 54, "B independent checks")
for r in rows("S6_update", 60):
    c = coverage[(r["fold"],)]
    check(c["common_covered"] == r["n_common"], r["fold"])
    if r["schedule"] == "background":
        continue
    test = "ramp" if r["schedule"] == "ramp_pos2" else "step" + str(float(r["amplitude"]))
    key = (r["fold"], test, r["method"])
    b = verified.pop(key)
    for k, name in [("bg", "background_exceed_rate_segment_equal"),
                    ("controlled", "controlled_exceed_rate_segment_equal"),
                    ("keep", "mean_retention_second_half_segment_equal"),
                    ("cutoff", "threshold"), ("n", "n_common")]:
        close(b[k], r[name])
    if r["method"] == "fixed":
        close(b["keep"], 1)
check(not verified, "unmatched B checks")
for r in rows("S6_amplitude80", 24):
    for suffix in ("endpoint", "segment_equal"):
        check(r["first_level_reached_80_" + suffix] == "False"
              and float(r["mean_controlled_exceed_" + suffix]) < 0.8, r)
print("OK: file digests, S5 576 contrasts, S6 64149 matches, 176 summaries, 54 replays.")
