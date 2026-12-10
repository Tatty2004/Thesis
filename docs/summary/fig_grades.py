"""Figure for summary.tex: (a) small-deck grade vs turn-end leaf error, (b) held-out test-pair grades.

Numbers copied from the result JSONs named in summary.tex (gate_f.json of each small-deck run,
results/valuenet/noise/*.json, grades/valuenet/g4final and g4frozen, ~/thesis_backup/grades/g4pre_*).
Run: /n/fs/scratch/rb5709/envs/torch/bin/python fig_grades.py  ->  fig_grades.pdf
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# (a) small deck (5 ranks x 3 suits, limit, flops 2c3c4d/5c6d4c), 100 trunk DCFR iterations,
# every river safely re-solved (tol 1e-3); x = held-hand mean |leaf error| / mean |exact value|, in %.
noise_rel = [(0.67, 0.0408), (2.29, 0.0442), (4.25, 0.0518), (8.33, 0.0807), (17.09, 0.1574)]
noise_scale = [(13.43, 0.1038), (26.24, 0.2003)]
curve = [(15.12, 0.1199), (12.15, 0.0951), (11.21, 0.0855), (9.65, 0.0710), (7.36, 0.0539), (6.26, 0.0435)]
curve_n = ["40k", "100k", "200k", "400k", "800k", "1.6M"]
ens = [(9.32, 0.0717), (8.20, 0.0653), (7.74, 0.0628), (7.53, 0.0645)]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.6))
x, y = zip(*noise_rel); ax.plot(x, y, "o-", color="0.55", label="exact values + random noise (relative)")
x, y = zip(*noise_scale); ax.plot(x, y, "s", color="0.55", mfc="white", label="exact values + random noise (absolute)")
x, y = zip(*curve); ax.plot(x, y, "D-", color="C0", label="trained network, 40k to 1.6M samples")
for (xi, yi), n in zip(curve, curve_n):
    if n in ("40k", "1.6M"):
        ax.annotate(n, (xi, yi), textcoords="offset points", xytext=(4, -10), fontsize=8, color="C0")
x, y = zip(*ens); ax.plot(x, y, "^", color="C1", label="ensembles of 2, 4, 6, 8 networks")
ax.axhline(0.0421, ls="--", lw=0.8, color="k")
ax.text(14.5, 0.046, "exact river leaves (gate C1)", fontsize=8)
ax.set_xlabel("turn-end leaf error on held hands (%)")
ax.set_ylabel("exploitability (chips / hand)")
ax.set_title("(a) small deck: cost of leaf error", fontsize=10)
ax.set_xlim(0, 28); ax.set_ylim(0, 0.21)
ax.legend(fontsize=7, loc="upper left", frameon=False)

pairs = ["Td5c2s / As9h6c", "AsKh4d / KdQdTd", "KhJd9c / 7h4c2c"]
grades = {"preliminary (sweep net)": [0.0329, 0.0336, 0.0388],
          "final retrain": [0.02722, 0.02673, 0.03061],
          "frozen net (op40 long2)": [0.02378, 0.02374, 0.02669]}
w = 0.26
for k, (name, g) in enumerate(grades.items()):
    pos = np.arange(3) + (k - 1) * w
    bx.bar(pos, g, w, label=f"{name}: mean {np.mean(g):.4f}", color=["0.75", "C0", "C2"][k])
bx.set_xticks(np.arange(3)); bx.set_xticklabels(pairs, fontsize=8)
bx.set_ylabel("exploitability (chips / hand)")
bx.set_title("(b) real deck: held-out test flop pairs", fontsize=10)
bx.set_ylim(0, 0.045)
bx.legend(fontsize=7, loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig("fig_grades.pdf")
