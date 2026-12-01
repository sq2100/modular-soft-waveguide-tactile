#!/usr/bin/env python3
"""Evaluate triaxial KNN inverse force estimation and bootstrap CIs on the 30 held-out test loads."""
import csv
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

DATA_DIR = Path(__file__).resolve().parent / "data"

grid_f, grid_pl = [], []
with (DATA_DIR / "forward_gpr_grid_9261pts.csv").open(encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        grid_f.append([float(row["Fx_grid_N"]), float(row["Fy_grid_N"]), float(row["Fz_grid_N"])])
        grid_pl.append([float(row["PL1_gpr_dB"]), float(row["PL2_gpr_dB"]), float(row["PL3_gpr_dB"])])
grid_f = np.asarray(grid_f)
grid_pl = np.asarray(grid_pl)

y_true, q_pl, y_saved = [], [], []
with (DATA_DIR / "heldout_test_30pts.csv").open(encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        y_true.append([float(row["Fx_true"]), float(row["Fy_true"]), float(row["Fz_true"])])
        q_pl.append([float(row["PL1"]), float(row["PL2"]), float(row["PL3"])])
        y_saved.append([float(row["Fx_pred_saved"]), float(row["Fy_pred_saved"]), float(row["Fz_pred_saved"])])
y_true = np.asarray(y_true)
q_pl = np.asarray(q_pl)
y_saved = np.asarray(y_saved)

dists = cdist(q_pl, grid_pl, metric="seuclidean", V=grid_pl.var(axis=0, ddof=1))
order = np.argsort(dists, axis=1, kind="stable")

specs = [("Fx", 0, 234, "maxmin"), ("Fy", 1, 143, "maxmin"), ("Fz", 2, 660, "mean")]
y_pred = np.zeros_like(y_true)
for _, ax, k, mode in specs:
    nbrs = grid_f[order[:, :k], ax]
    y_pred[:, ax] = 0.5 * (nbrs.max(axis=1) + nbrs.min(axis=1)) if mode == "maxmin" else nbrs.mean(axis=1)

rng = np.random.default_rng(20261121)
idx_boot = rng.integers(0, len(y_true), size=(200_000, len(y_true)))

print("Held-out test evaluation (n = 30):")
for name, ax, k, mode in specs:
    err = y_pred[:, ax] - y_true[:, ax]
    rmse = float(np.sqrt(np.mean(err ** 2)))
    r2 = float(1.0 - np.sum(err ** 2) / np.sum((y_true[:, ax] - y_true[:, ax].mean()) ** 2))

    yt_b = y_true[idx_boot, ax]
    yp_b = y_pred[idx_boot, ax]
    rmse_b = np.sqrt(np.mean((yp_b - yt_b) ** 2, axis=1))
    sse_b = np.sum((yp_b - yt_b) ** 2, axis=1)
    sst_b = np.sum((yt_b - yt_b.mean(axis=1, keepdims=True)) ** 2, axis=1)
    r2_b = 1.0 - sse_b / sst_b

    rmse_ci = np.percentile(rmse_b, [2.5, 97.5])
    r2_ci = np.percentile(r2_b, [2.5, 97.5])
    print(f"  {name} (k={k:3d}, {mode:6s}): RMSE = {rmse:.3f} N [{rmse_ci[0]:.3f}, {rmse_ci[1]:.3f}] | R^2 = {r2:.3f} [{r2_ci[0]:.3f}, {r2_ci[1]:.3f}]")
