"""Case study 1: Hillstrom email RCT (64,000 customers, 3 arms).

Usage: python hillstrom_case_study.py path/to/hillstrom.csv [out.json]

Pre-experiment covariates used for CUPED: past-year spend (history), months
since last purchase (recency), past mens/womens purchase flags, newbie flag.
All are measured before the March 2008 campaign, so the treatment cannot move them.
"""

import json
import sys

import duckdb
import numpy as np
import pandas as pd

import abstats as ab

path = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None
df = pd.read_csv(path)
COVS = ["history", "recency", "mens", "womens", "newbie"]
METRICS = ["visit", "conversion", "spend"]
results = {"rows": len(df)}

counts = df["segment"].value_counts().sort_index()
srm = ab.srm_test(counts.values)
results["srm"] = {"counts": counts.to_dict(), "p_value": srm.p_value, "mismatch": srm.mismatch}
print(f"SRM across 3 arms: {counts.to_dict()}  p={srm.p_value:.3f}")

ctrl = df[df.segment == "No E-Mail"]
results["comparisons"] = {}
for arm in ["Mens E-Mail", "Womens E-Mail"]:
    trt = df[df.segment == arm]
    for m in METRICS:
        r = ab.cuped(ctrl[m], trt[m], ctrl[COVS], trt[COVS])
        # practical threshold: 5% of the control mean
        v = ab.classify(r.adjusted, practical_threshold=0.05 * r.raw.mean_control)
        results["comparisons"][f"{arm}|{m}"] = {
            "control_mean": r.raw.mean_control,
            "treatment_mean": r.raw.mean_treatment,
            "raw_abs_lift": r.raw.abs_lift,
            "raw_ci": r.raw.abs_ci,
            "raw_rel_lift": r.raw.rel_lift,
            "raw_p": r.raw.p_value,
            "cuped_abs_lift": r.adjusted.abs_lift,
            "cuped_ci": r.adjusted.abs_ci,
            "cuped_rel_ci": r.adjusted.rel_ci,
            "cuped_p": r.adjusted.p_value,
            "variance_reduction": r.variance_reduction,
            "verdict": v.label,
            "achieved_mde_80pct": v.achieved_mde,
        }
        print(
            f"{arm:14s} {m:10s} raw lift {r.raw.abs_lift:+.5f} "
            f"CI [{r.raw.abs_ci[0]:+.5f},{r.raw.abs_ci[1]:+.5f}] | CUPED lift "
            f"{r.adjusted.abs_lift:+.5f} CI [{r.adjusted.abs_ci[0]:+.5f},"
            f"{r.adjusted.abs_ci[1]:+.5f}] | var red {r.variance_reduction:6.2%} | {v.label}"
        )

# Warehouse path: sufficient statistics in SQL (BigQuery-compatible syntax), run on DuckDB.
sql_path = __file__.replace("hillstrom_case_study.py", "../sql/sufficient_stats.sql")
with open(sql_path) as fh:
    sql = fh.read()
con = duckdb.connect()
con.register("events", df.rename(columns={"segment": "variant", "spend": "metric_value"}))
agg = con.execute(sql).df().set_index("variant")
c, t = agg.loc["No E-Mail"], agg.loc["Mens E-Mail"]
sql_res = ab.compare_from_stats(c["n"], c["mean"], c["var"], t["n"], t["mean"], t["var"])
py_res = ab.compare(ctrl["spend"], df[df.segment == "Mens E-Mail"]["spend"])
match = np.allclose(
    [sql_res.abs_lift, sql_res.se, sql_res.p_value], [py_res.abs_lift, py_res.se, py_res.p_value]
)
results["sql_path_matches_python"] = bool(match)
print(f"SQL sufficient-stats path matches in-memory result: {match}")

print(
    f"Design check: users/arm to detect +5% relative conversion at the "
    f"{ctrl.conversion.mean():.3%} control baseline:",
    ab.sample_size_proportion(ctrl.conversion.mean(), 0.05),
)
results["n_per_arm_for_5pct_rel_conversion"] = ab.sample_size_proportion(
    ctrl.conversion.mean(), 0.05
)

if out:
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2, default=float)
