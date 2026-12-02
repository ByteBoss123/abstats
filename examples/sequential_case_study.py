"""Case study 2: monitoring a landing-page test with group sequential boundaries.

Usage: python sequential_case_study.py path/to/ab_data.csv [out.json] [n_perm]

Data: Udacity e-commerce landing-page A/B test, 294,478 timestamped rows,
Jan 2 - Jan 24, 2017. Cleaning follows the standard rules: drop rows whose
group and landing_page disagree, then keep each user's first row.

Part A replays the test as it arrived: 5 planned looks at 20/40/60/80/100% of
users, O'Brien-Fleming-type spending, versus naive daily peeking at |z| >= 1.96.

Part B is an A/A check on the real data: shuffle arm labels (keeping each
user's real timestamp and outcome), so the true effect is exactly zero, and
count how often each monitoring rule declares a winner.
"""

import json
import sys

import numpy as np
import pandas as pd

import abstats as ab

path = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None
n_perm = int(sys.argv[3]) if len(sys.argv) > 3 else 2000

raw = pd.read_csv(path, parse_dates=["timestamp"])
ok = ((raw.group == "treatment") & (raw.landing_page == "new_page")) | (
    (raw.group == "control") & (raw.landing_page == "old_page")
)
df = raw[ok].sort_values("timestamp").drop_duplicates("user_id", keep="first")
df = df.reset_index(drop=True)
res = {"raw_rows": len(raw), "dropped_mismatch": int((~ok).sum()), "clean_rows": len(df)}
print(res)

srm = ab.srm_test(df.group.value_counts().values)
res["srm_p"] = srm.p_value
print(f"SRM p={srm.p_value:.3f}")

y = df.converted.to_numpy(float)
trt = (df.group == "treatment").to_numpy()
N = len(df)


def z_at(n, y=y, trt=trt):
    r = ab.compare(y[:n][~trt[:n]], y[:n][trt[:n]])
    return r.z


# ---- Part A: replay ----
t_plan = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
z_looks = [z_at(round(f * N)) for f in t_plan]
dec = ab.sequential_test(z_looks, t_plan)
final = ab.compare(y[~trt], y[trt])
verdict = ab.classify(final, practical_threshold=0.005)  # 0.5 pp of a ~12% rate
res["looks"] = [
    {"t": float(f), "z": float(z), "bound": float(b)} for f, z, b in zip(t_plan, z_looks, dec.bounds)
]
res["sequential_stopped"] = dec.stopped
res["final"] = {
    "control_rate": final.mean_control,
    "treatment_rate": final.mean_treatment,
    "abs_lift": final.abs_lift,
    "abs_ci": final.abs_ci,
    "rel_ci": final.rel_ci,
    "p": final.p_value,
    "verdict": verdict.label,
    "achieved_mde": verdict.achieved_mde,
}
for row in res["looks"]:
    print(f"look t={row['t']:.1f}  z={row['z']:+.3f}  OBF bound +-{row['bound']:.3f}")
print("final:", res["final"])

day = df.timestamp.dt.floor("D")
day_end = np.searchsorted(day.to_numpy(), np.sort(day.unique()), side="right")
daily_z = [z_at(int(e)) for e in day_end]
res["daily_looks"] = len(day_end)
res["naive_daily_crossed"] = bool(np.any(np.abs(daily_z) >= 1.96))
res["daily_min_max_z"] = [float(min(daily_z)), float(max(daily_z))]
print(f"{len(day_end)} daily looks, z range {min(daily_z):+.2f} to {max(daily_z):+.2f}")

# ---- Part B: A/A on real data ----
rng = np.random.default_rng(7)
t_daily = day_end / N
b_daily = ab.boundaries(t_daily)
b_plan = dec.bounds
plan_idx = np.round(t_plan * N).astype(int)
cum_y = np.cumsum(y)
hits = {"naive_daily": 0, "obf_daily": 0, "obf_5_looks": 0, "fixed_final": 0}
for _ in range(n_perm):
    g = rng.permutation(trt)
    cn_t = np.cumsum(g)
    cy_t = np.cumsum(y * g)

    def zs(idx, cn_t=cn_t, cy_t=cy_t):
        idx = idx - 1
        nt, nc = cn_t[idx], idx + 1 - cn_t[idx]
        yt, yc = cy_t[idx], cum_y[idx] - cy_t[idx]
        pt, pc = yt / nt, yc / nc
        return (pt - pc) / np.sqrt(pt * (1 - pt) / nt + pc * (1 - pc) / nc)

    zd, zp = zs(day_end), zs(plan_idx)
    hits["naive_daily"] += np.any(np.abs(zd) >= 1.96)
    hits["obf_daily"] += np.any(np.abs(zd) >= b_daily)
    hits["obf_5_looks"] += np.any(np.abs(zp) >= b_plan)
    hits["fixed_final"] += abs(zp[-1]) >= 1.959964
res["aa_permutations"] = n_perm
res["aa_false_positive_rate"] = {k: v / n_perm for k, v in hits.items()}
print("A/A false-positive rates:", res["aa_false_positive_rate"])

res["max_n_inflation_obf_5"] = ab.inflation_factor(t_plan)
res["max_n_inflation_pocock_5"] = ab.inflation_factor(t_plan, spending="pocock")
print("inflation OBF/Pocock:", res["max_n_inflation_obf_5"], res["max_n_inflation_pocock_5"])

if out:
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2, default=float)
