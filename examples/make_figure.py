"""Render docs/sequential_monitoring.png from results/sequential.json."""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open(sys.argv[1]) as fh:
    res = json.load(fh)
out = sys.argv[2]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
t = [r["t"] for r in res["looks"]]
z = [r["z"] for r in res["looks"]]
b = [r["bound"] for r in res["looks"]]
a1.plot(t, b, "-o", color="#1f3864", label="O'Brien-Fleming boundary")
a1.plot(t, [-x for x in b], "-o", color="#1f3864")
a1.axhline(1.96, ls="--", color="#b04a3a", lw=1, label="naive |z| = 1.96")
a1.axhline(-1.96, ls="--", color="#b04a3a", lw=1)
a1.plot(t, z, "-s", color="#d08c2b", label="observed z (real test)")
a1.axhline(0, color="#999", lw=0.6)
a1.set_xlabel("information fraction")
a1.set_ylabel("z statistic")
a1.set_title("Landing-page test, 5 planned looks")
a1.legend(fontsize=8, frameon=False)

fp = res["aa_false_positive_rate"]
labels = ["naive daily\npeeking", "OBF bounds,\ndaily looks", "OBF bounds,\n5 looks", "single final\ntest"]
vals = [fp["naive_daily"], fp["obf_daily"], fp["obf_5_looks"], fp["fixed_final"]]
bars = a2.bar(labels, [v * 100 for v in vals], color=["#b04a3a", "#1f3864", "#1f3864", "#7f7f7f"])
a2.axhline(5, ls="--", color="#333", lw=1)
for bar, v in zip(bars, vals):
    a2.text(bar.get_x() + bar.get_width() / 2, v * 100 + 0.9, f"{v:.2%}", ha="center", fontsize=9)
a2.set_ylabel("false-positive rate (%)")
a2.set_title(f"A/A on real data, {res['aa_permutations']:,} label shuffles")
for ax in (a1, a2):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(out, dpi=150)
