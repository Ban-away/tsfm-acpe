import sys
sys.path.insert(0, "experiments/supplement/UCI_MGT_EE")
import run_relation_injection_anchored as r

d, _ = r.load_data()
tr = d[d.split == "train"]
sc, m = r.fit_arx(tr)
te = d[d.experiment == 4]
a = max(60, int(0.6 * len(te)))
f = r.predict_anchored(te, sc, m, a)
print("anchor", a)
print("first", f[a:a+5])
print("after60", f[a+60:a+65])
print("last", f[-5:])

def predict_free(df, scaler, model, anchor):
    power = df.el_power.to_numpy(copy=True)
    voltage = df.input_voltage.to_numpy()
    forecast = power.copy()
    for t in range(anchor, len(df)):
        x = scaler.transform(r.feature_at(forecast, voltage, t))
        forecast[t] = model.predict(x)[0]
    return forecast

free = predict_free(te, sc, m, a)
import numpy as np
print("max_abs_diff", np.max(np.abs(free - f)))
print("after60_free", free[a+60:a+65])
print("after60_rolling", f[a+60:a+65])
actual = te.el_power.to_numpy()
print("max_abs_free_vs_actual_first60", np.max(np.abs(free[a:a+60]-actual[a:a+60])))
print("free59_actual59", free[a+59], actual[a+59])
print("free60_actual60", free[a+60], actual[a+60])
print("ids", id(f), id(free), id(actual))
