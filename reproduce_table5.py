"""Analysis script (not the original measurement code).
Recomputes the latency-model parameters of Table 5 from main_runs.csv:
  T_CPU = alpha*N (through the origin), T_total = t0 + beta*N, N in megapixels.
Medians over runs are used; both Gaussian filters share one CPU baseline.
Usage: python reproduce_table5.py [path/to/main_runs.csv]
Requires: numpy, pandas
"""
import sys
import numpy as np
import pandas as pd

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "main_runs.csv")
df["N"] = df["size"].map(lambda s: np.prod([int(v) for v in s.split("x")]) / 1e6)

rows = []
for name in df["filter"].unique():
    own = df[df["filter"] == name]
    base = df[df["filter"].str.startswith("Gaussian")] if name.startswith("Gaussian") else own
    cpu = base.groupby("N")["cpu_median_ms"].median()
    n = cpu.index.values
    alpha = n @ cpu.values / (n @ n)
    for mode in "AD":
        total = own.groupby("N")[f"tot_{mode}_median_ms"].median()
        x, y = total.index.values, total.values
        beta, t0 = np.polyfit(x, y, 1)
        r2 = 1 - ((y - (t0 + beta * x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        n_star = t0 / (alpha - beta) if alpha > beta else np.nan
        rows.append((name, mode, alpha, t0, beta, r2, n_star))

out = pd.DataFrame(rows, columns=["filter", "mode", "alpha", "t0_ms", "beta", "R2", "N_star_MP"])
print(out.round(3).to_string(index=False))
out.to_csv("table5_reproduced.csv", index=False)
