"""Case study 3: Criteo Uplift v2.1 (13.98M users) analyzed from BigQuery aggregates.

Usage: python criteo_bigquery_case_study.py STATS_JSON BALANCE_JSON [out.json]

The per-arm sufficient statistics come from sql/criteo_bigquery.sql, run in
BigQuery. CUPED is done in the warehouse: theta is the OLS fit of each metric
on the 12 pre-treatment features (pooled over both arms, treatment excluded),
fitted with BigQuery ML's normal-equation solver. The adjusted metric is
y - y_hat; its arm means differ from the raw arm means only by the arm's
covariate imbalance, and the pooled mean of y_hat equals the pooled mean of y,
so the adjusted arm mean is residual_mean + pooled_mean(y).
"""

import json
import sys

import abstats as ab

with open(sys.argv[1]) as fh:
    rows = {int(r["treatment"]): r for r in json.load(fh)}
with open(sys.argv[2]) as fh:
    bal_rows = json.load(fh)
out = sys.argv[3] if len(sys.argv) > 3 else None
c, t = rows[0], rows[1]
n_c, n_t = int(c["n"]), int(t["n"])
res = {"n_control": n_c, "n_treatment": n_t}

# Criteo documents an 85% treatment share.
srm = ab.srm_test([n_c, n_t], expected_share=[0.15, 0.85])
res["srm"] = {"treatment_share": n_t / (n_c + n_t), "p_value": srm.p_value, "mismatch": srm.mismatch}
print(f"n control {n_c:,}  treatment {n_t:,}  share {n_t / (n_c + n_t):.5f}  SRM p={srm.p_value:.3g}")

bal = ab.balance_from_smd(
    [r["smd"] for r in bal_rows], n_c, n_t, names=[r["feature"] for r in bal_rows]
)
res["balance"] = {
    "max_abs_smd": max(abs(v) for v in bal.smd),
    "min_abs_z": min(abs(v) for v in bal.z),
    "max_abs_z": max(abs(v) for v in bal.z),
    "imbalanced": list(bal.imbalanced),
    "ok": bal.ok,
}
print(
    f"balance: {len(bal.imbalanced)}/12 features imbalanced beyond chance; "
    f"|SMD| up to {res['balance']['max_abs_smd']:.4f}, |z| {res['balance']['min_abs_z']:.1f} "
    f"to {res['balance']['max_abs_z']:.1f}"
)

for metric, key in [("visit", "visit"), ("conversion", "conv")]:
    m_c, m_t = float(c[f"{key}_mean"]), float(t[f"{key}_mean"])
    raw = ab.compare_from_stats(n_c, m_c, float(c[f"{key}_var"]), n_t, m_t, float(t[f"{key}_var"]))
    pooled = (n_c * m_c + n_t * m_t) / (n_c + n_t)
    adj = ab.compare_from_stats(
        n_c, float(c[f"{key}_resid_mean"]) + pooled, float(c[f"{key}_resid_var"]),
        n_t, float(t[f"{key}_resid_mean"]) + pooled, float(t[f"{key}_resid_var"]),
    )
    vr = 1 - adj.se**2 / raw.se**2
    res[metric] = {
        "control_rate": m_c,
        "treatment_rate": m_t,
        "raw_abs_lift": raw.abs_lift,
        "raw_ci": raw.abs_ci,
        "raw_rel_lift": raw.rel_lift,
        "raw_rel_ci": raw.rel_ci,
        "raw_p": raw.p_value,
        "cuped_abs_lift": adj.abs_lift,
        "cuped_ci": adj.abs_ci,
        "cuped_p": adj.p_value,
        "variance_reduction": vr,
        "sample_size_equivalent": 1 / (1 - vr),
        "cuped_shift_in_raw_se": (adj.abs_lift - raw.abs_lift) / raw.se,
    }
    print(
        f"{metric:10s} {m_c:.5%} -> {m_t:.5%}  raw lift {raw.abs_lift:+.5f} "
        f"CI [{raw.abs_ci[0]:+.5f},{raw.abs_ci[1]:+.5f}] rel {raw.rel_lift:+.1%} | "
        f"CUPED lift {adj.abs_lift:+.5f} CI [{adj.abs_ci[0]:+.5f},{adj.abs_ci[1]:+.5f}] | "
        f"variance reduction {vr:.1%} | shift {(adj.abs_lift - raw.abs_lift) / raw.se:+.1f} raw SE"
    )
res["use"] = "cuped" if bal.ok else "raw, flagged: covariates imbalanced"
print("estimate to report:", res["use"])

if out:
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2, default=float)
