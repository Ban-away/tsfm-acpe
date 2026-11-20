import sys
sys.path.insert(0, "experiments/supplement/AeroEngine")
import run_aero_pair_residual as r
import numpy as np
import pandas as pd
from pathlib import Path

root = r.ROOT
noise = "Noise0"
train = np.concatenate([r.read_file(root / "FlightTrajectoryForTraining" / noise / f"TrainNonFault{temp}.txt") for temp in [-15, 0, 30]])
center = np.median(train, axis=0)
scale = np.maximum(1.4826 * np.median(np.abs(train - center), axis=0), 1e-6)
for fault in ["NonFault", "FanFault", "HPCFault", "HPTFault", "LPTFault"]:
    values = np.concatenate([r.read_file(root / "FlightTrajectoryForTesting" / noise / f"Test{fault}RandTemp{i}.txt") for i in [1, 2]])
    z = np.abs(values - center) / scale
    print(fault, "rows", len(values), "mean_z_per_pair", np.mean(z, axis=0), "median_z_per_pair", np.median(z, axis=0), "mean_all", np.mean(z), "p95_all", np.quantile(z,0.95), "p99_all", np.quantile(z,0.99))
print("center", center)
print("scale", scale)
for fault in ["NonFault", "FanFault"]:
    raw = pd.concat([pd.read_csv(root / "FlightTrajectoryForTesting" / noise / f"Test{fault}RandTemp{i}.txt", header=None, sep=",", skipinitialspace=True) for i in [1, 2]]).to_numpy(dtype=float)
    sensor = raw[:, [0, 2, 16, 18, 22, 24]]
    model = raw[:, [1, 3, 17, 19, 23, 25]]
    print("first_sensor", sensor[0])
    print("first_model", model[0])
    valid = np.isfinite(sensor).all(axis=1) & np.isfinite(model).all(axis=1)
    print("percent", fault, np.mean(np.abs((sensor[valid] - model[valid]) / np.maximum(np.abs(model[valid]), 1e-6)), axis=0), np.mean(np.abs((sensor[valid]-model[valid])/np.maximum(np.abs(model[valid]),1e-6))))
    z = np.abs(values - center) / scale
    print("mean_squared_z", fault, np.mean(z*z), "mean_z", np.mean(z))

from sklearn.metrics import roc_auc_score
normal_values = np.concatenate([r.read_file(root / "FlightTrajectoryForTesting" / noise / f"TestNonFaultRandTemp{i}.txt") for i in [1, 2]])
for fault in ["FanFault", "HPCFault", "HPTFault", "LPTFault"]:
    fault_values = np.concatenate([r.read_file(root / "FlightTrajectoryForTesting" / noise / f"Test{fault}RandTemp{i}.txt") for i in [1, 2]])
    y = np.r_[np.zeros(len(normal_values)), np.ones(len(fault_values))]
    for j in range(6):
        scores = np.r_[np.abs(normal_values[:, j] - center[j]) / scale[j], np.abs(fault_values[:, j] - center[j]) / scale[j]]
        print("pair_auc", fault, j, round(roc_auc_score(y, scores), 4))
    normal_z = np.abs(normal_values - center) / scale
    fault_z = np.abs(fault_values - center) / scale
    for q in [0.95, 0.99, 0.999, 1.0]:
        ns = np.quantile(normal_z, q, axis=0)
        fs = np.quantile(fault_z, q, axis=0)
        print("tail", fault, q, "normal_mean", ns.mean(), "fault_mean", fs.mean(), "normal_max", ns.max(), "fault_max", fs.max())
