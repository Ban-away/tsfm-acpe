import sys
sys.path.insert(0, "experiments/supplement/AeroEngine")
import aero_e34_reproduce as original
import pandas as pd
import numpy as np

path = original.TEST + "/TestNonFaultRandTemp1.txt"
a = original.load_file(path)
b = pd.read_csv(path, header=None, sep=",", skipinitialspace=True).to_numpy(dtype=float)
print("shapes", a.shape, b.shape)
print("first original", a[0])
print("first pandas", b[0])
print("max_abs", np.nanmax(np.abs(a[:min(len(a),len(b))] - b[:min(len(a),len(b))])))
print("original_score_first_window", original.score_e3(a[:3000]))
pairs = original.PAIR_COLS
sensor = b[:, [i for i, _ in pairs]]
model = b[:, [j for _, j in pairs]]
print("pandas_score_first_window", np.mean(np.abs(sensor[:3000] - model[:3000])))
print("original_score_all_windows", np.mean([original.score_e3(a[j*3000:(j+1)*3000]) for j in range(len(a)//3000)]))
valid = np.isfinite(sensor).all(axis=1) & np.isfinite(model).all(axis=1)
print("pandas_score_all", np.mean(np.abs(sensor-model)))
print("pandas_score_all_valid", np.mean(np.abs(sensor[valid]-model[valid])))
